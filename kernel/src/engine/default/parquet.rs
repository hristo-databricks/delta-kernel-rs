//! Default Parquet handler implementation

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use crate::arrow::array::builder::{MapBuilder, MapFieldNames, StringBuilder};
use crate::arrow::array::{new_null_array, ArrayRef, Int32Array, StructArray};
use crate::arrow::array::{BooleanArray, Int64Array, RecordBatch, StringArray};
use crate::arrow::datatypes::{DataType as ArrowDataType, Field, Fields};
use crate::parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
};
use crate::parquet::arrow::arrow_writer::ArrowWriter;
use crate::parquet::arrow::async_reader::{ParquetObjectReader, ParquetRecordBatchStreamBuilder};
use futures::StreamExt;
use object_store::path::Path;
use object_store::DynObjectStore;
use rand::{thread_rng, RngCore};
use uuid::Uuid;

use super::file_stream::{FileOpenFuture, FileOpener, FileStream};
use super::UrlExt;
use crate::engine::arrow_conversion::TryIntoArrow as _;
use crate::engine::arrow_data::ArrowEngineData;
use crate::engine::arrow_utils::{fixup_parquet_read, generate_mask, get_requested_indices};
use crate::engine::default::executor::TaskExecutor;
use crate::engine::parquet_row_group_skipping::ParquetRowGroupSkipping;
use crate::schema::SchemaRef;
use crate::{
    DeltaResult, EngineData, Error, FileDataReadResultIterator, FileMeta, ParquetHandler,
    PredicateRef,
};

/// Create a Z85-encoded deletion vector from row indices
/// Returns (z85_encoded_string, size_before_encoding, cardinality)  
/// Uses the same format as delta-kernel-rs expects: magic number + RoaringTreemap data
fn create_deletion_vector_z85(deleted_row_indices: &[u32]) -> DeltaResult<(String, i32, i64)> {
    use roaring::RoaringTreemap;
    use std::io::Write;
    use z85::encode;

    // Create RoaringTreemap from row indices (convert u32 to u64 for TreeMap)
    let mut treemap = RoaringTreemap::new();
    for &row_idx in deleted_row_indices {
        treemap.insert(row_idx as u64);
    }

    // Create the proper format: magic number + serialized treemap
    let mut buf = Vec::new();
    let magic: u32 = 1681511377; // Same magic number used by delta-kernel-rs
    buf.write_all(&magic.to_le_bytes())
        .map_err(|e| Error::generic(format!("Failed to write magic number: {}", e)))?;

    treemap
        .serialize_into(&mut buf)
        .map_err(|e| Error::generic(format!("Failed to serialize RoaringTreemap: {}", e)))?;

    // Z85 encode the entire buffer (magic + data)
    let z85_encoded = encode(&buf);

    let size_before_encoding = buf.len() as i32;
    let cardinality = deleted_row_indices.len() as i64;

    Ok((z85_encoded, size_before_encoding, cardinality))
}

#[derive(Debug)]
pub struct DefaultParquetHandler<E: TaskExecutor> {
    store: Arc<DynObjectStore>,
    task_executor: Arc<E>,
    readahead: usize,
}

/// Metadata of a data file (typically a parquet file).
///
/// Currently just includes the the number of records as statistics, but will expand to include
/// more statistics and other metadata in the future.
#[derive(Debug)]
pub struct DataFileMetadata {
    file_meta: FileMeta,
    // NB: We use usize instead of u64 since arrow uses usize for record batch sizes
    num_records: usize,
}

impl DataFileMetadata {
    pub fn new(file_meta: FileMeta, num_records: usize) -> Self {
        Self {
            file_meta,
            num_records,
        }
    }

    /// Create DataFileMetadata for an existing file with specified path and metadata
    /// Used for creating metadata without actually writing a new parquet file
    pub fn for_existing_file(
        file_path: String,
        size: u64,
        modification_time: i64,
        num_records: usize,
    ) -> Self {
        let location = url::Url::parse(&format!("file:///{}", file_path))
            .unwrap_or_else(|_| url::Url::parse("file:///unknown.parquet").unwrap());
        let file_meta = FileMeta::new(location, modification_time, size);
        Self {
            file_meta,
            num_records,
        }
    }

    pub fn as_remove_record_batch(&self) -> DeltaResult<Box<dyn EngineData>> {
        // This works on a single file level...
        // How can I get this to work for multiple files?
        let DataFileMetadata {
            file_meta,
            num_records: _,
        } = self;
        let remove_files_schema = crate::transaction::remove_files_schema();

        let path = Arc::new(StringArray::from(vec![file_meta.location.to_string()]));
        let data_change = Arc::new(BooleanArray::from(vec![true]));
        let deletion_timestamp = Arc::new(Int64Array::from(vec![file_meta.last_modified]));

        Ok(Box::new(ArrowEngineData::new(RecordBatch::try_new(
            Arc::new(remove_files_schema.as_ref().try_into_arrow()?),
            vec![path, deletion_timestamp, data_change],
        )?)))
    }

    // convert DataFileMetadata into a record batch which matches the 'add_files_schema' schema
    fn as_record_batch(
        &self,
        partition_values: &HashMap<String, String>,
        data_change: bool,
    ) -> DeltaResult<Box<dyn EngineData>> {
        self.as_record_batch_with_dv(partition_values, data_change, None, None, None)
    }

    fn as_record_batch_with_dv(
        &self,
        partition_values: &HashMap<String, String>,
        data_change: bool,
        dv_serialized: Option<String>, // z85 encoded
        dv_size_before_encoding: Option<i32>,
        dv_cardinality: Option<i64>, // number of removed rows in dv.
    ) -> DeltaResult<Box<dyn EngineData>> {
        let DataFileMetadata {
            file_meta:
                FileMeta {
                    location,
                    last_modified,
                    size,
                },
            num_records,
        } = self;
        let add_files_schema = crate::transaction::add_files_schema();

        // create the record batch of the write metadata
        // For Delta format compatibility, store only the relative filename, not the full URL
        let filename = location
            .path_segments()
            .and_then(|segments| segments.last())
            .unwrap_or("unknown.parquet");
        let path = Arc::new(StringArray::from(vec![filename.to_string()]));
        let key_builder = StringBuilder::new();
        let val_builder = StringBuilder::new();
        let names = MapFieldNames {
            entry: "key_value".to_string(),
            key: "key".to_string(),
            value: "value".to_string(),
        };
        let mut builder = MapBuilder::new(Some(names), key_builder, val_builder);
        for (k, v) in partition_values {
            builder.keys().append_value(k);
            builder.values().append_value(v);
        }
        builder.append(true)?;
        let partitions = Arc::new(builder.finish());
        // this means max size we can write is i64::MAX (~8EB)
        let size: i64 = (*size)
            .try_into()
            .map_err(|_| Error::generic("Failed to convert parquet metadata 'size' to i64"))?;
        let size = Arc::new(Int64Array::from(vec![size]));
        let data_change = Arc::new(BooleanArray::from(vec![data_change]));
        let modification_time = Arc::new(Int64Array::from(vec![*last_modified]));
        let num_records = Arc::new(Int64Array::from(vec![*num_records as i64]));

        // dv proto
        if let Some(dv_serialized) = dv_serialized {
            let fields: Fields = vec![
                Arc::new(Field::new("storageType", ArrowDataType::Utf8, false)),
                Arc::new(Field::new("pathOrInlineDv", ArrowDataType::Utf8, false)),
                Arc::new(Field::new("offset", ArrowDataType::Int32, true)),
                Arc::new(Field::new("sizeInBytes", ArrowDataType::Int32, false)),
                Arc::new(Field::new("cardinality", ArrowDataType::Int64, false)),
            ]
            .into();

            let cols: Vec<ArrayRef> = vec![
                Arc::new(StringArray::from(vec!["i"])), // inline DV
                Arc::new(StringArray::from(vec![dv_serialized])),
                Arc::new(Int32Array::from(vec![None::<i32>])),
                Arc::new(Int32Array::from(vec![
                    (dv_size_before_encoding.unwrap_or(0)),
                ])),
                Arc::new(Int64Array::from(vec![(dv_cardinality.unwrap_or(0))])),
            ];

            let dv: Arc<StructArray> = Arc::new(StructArray::new(fields, cols, None));

            // Don't create stats and tags - generate_adds will handle them
            Ok(Box::new(ArrowEngineData::new(RecordBatch::try_new(
                Arc::new(add_files_schema.as_ref().try_into_arrow()?),
                vec![
                    path,
                    partitions,
                    size,
                    modification_time,
                    data_change,
                    num_records.clone(),
                    dv,
                ],
            )?)))
        } else {
            // Don't create stats and tags - generate_adds will handle them
            let dv_fields: Fields = vec![
                Arc::new(Field::new("storageType", ArrowDataType::Utf8, false)),
                Arc::new(Field::new("pathOrInlineDv", ArrowDataType::Utf8, false)),
                Arc::new(Field::new("offset", ArrowDataType::Int32, true)),
                Arc::new(Field::new("sizeInBytes", ArrowDataType::Int32, false)),
                Arc::new(Field::new("cardinality", ArrowDataType::Int64, false)),
            ]
            .into();
            let dv_type = ArrowDataType::Struct(dv_fields);
            let dv: ArrayRef = new_null_array(&dv_type, 1);
            Ok(Box::new(ArrowEngineData::new(RecordBatch::try_new(
                Arc::new(add_files_schema.as_ref().try_into_arrow()?),
                vec![
                    path,
                    partitions,
                    size,
                    modification_time,
                    data_change,
                    num_records.clone(),
                    dv,
                ],
            )?)))
        }
    }
}

impl<E: TaskExecutor> DefaultParquetHandler<E> {
    pub fn new(store: Arc<DynObjectStore>, task_executor: Arc<E>) -> Self {
        Self {
            store,
            task_executor,
            readahead: 10,
        }
    }

    /// Max number of batches to read ahead while executing [Self::read_parquet_files()].
    ///
    /// Defaults to 10.
    pub fn with_readahead(mut self, readahead: usize) -> Self {
        self.readahead = readahead;
        self
    }

    // Write `data` to `{path}/<uuid>.parquet` as parquet using ArrowWriter and return the parquet
    // metadata (where `<uuid>` is a generated UUIDv4).
    //
    // Note: after encoding the data as parquet, this issues a PUT followed by a HEAD to storage in
    // order to obtain metadata about the object just written.
    async fn write_parquet(
        &self,
        path: &url::Url,
        data: Box<dyn EngineData>,
    ) -> DeltaResult<DataFileMetadata> {
        let batch: Box<_> = ArrowEngineData::try_from_engine_data(data)?;
        let record_batch = batch.record_batch();
        let num_records = record_batch.num_rows();

        let mut buffer = vec![];
        let mut writer = ArrowWriter::try_new(&mut buffer, record_batch.schema(), None)?;
        writer.write(record_batch)?;
        writer.close()?; // writer must be closed to write footer

        let size: u64 = buffer
            .len()
            .try_into()
            .map_err(|_| Error::generic("unable to convert usize to u64"))?;
        // Generate UUID using Builder with explicit random bytes to ensure uniqueness
        let mut rng = thread_rng();
        let mut bytes = [0u8; 16];
        rng.fill_bytes(&mut bytes);
        let uuid = Uuid::from_bytes(bytes);
        let name: String = format!("{}.parquet", uuid);
        println!("delta-kernel-rs: Generated parquet filename: {}", name);
        // fail if path does not end with a trailing slash
        if !path.path().ends_with('/') {
            return Err(Error::generic(format!(
                "Path must end with a trailing slash: {path}"
            )));
        }
        let path = path.join(&name)?;

        self.store
            .put(&Path::from_url_path(path.path())?, buffer.into())
            .await?;

        let metadata = self.store.head(&Path::from_url_path(path.path())?).await?;
        let modification_time = metadata.last_modified.timestamp_millis();
        if size != metadata.size {
            return Err(Error::generic(format!(
                "Size mismatch after writing parquet file: expected {}, got {}",
                size, metadata.size
            )));
        }

        let file_meta = FileMeta::new(path, modification_time, size);
        Ok(DataFileMetadata::new(file_meta, num_records))
    }

    /// Write `data` to `{path}/<uuid>.parquet` as parquet using ArrowWriter and return the parquet
    /// metadata as an EngineData batch which matches the [add file metadata] schema (where `<uuid>`
    /// is a generated UUIDv4).
    ///
    /// [add file metadata]: crate::transaction::add_files_schema
    pub async fn write_parquet_file(
        &self,
        path: &url::Url,
        data: Box<dyn EngineData>,
        partition_values: HashMap<String, String>,
        data_change: bool,
    ) -> DeltaResult<Box<dyn EngineData>> {
        let parquet_metadata = self.write_parquet(path, data).await?;
        parquet_metadata.as_record_batch(&partition_values, data_change)
    }

    pub async fn write_parquet_file_with_dv(
        &self,
        path: &url::Url,
        data: Box<dyn EngineData>,
        partition_values: HashMap<String, String>,
        data_change: bool,
        dv_serialized: String, // z85 encoded
        dv_size_before_encoding: i32,
        dv_cardinality: i64, // number of removed rows in dv.
    ) -> DeltaResult<Box<dyn EngineData>> {
        let parquet_metadata = self.write_parquet(path, data).await?;
        parquet_metadata.as_record_batch_with_dv(
            &partition_values,
            data_change,
            Some(dv_serialized),
            Some(dv_size_before_encoding),
            Some(dv_cardinality),
        )
    }

    pub async fn write_remove_parquet_file(
        &self,
        file_meta: &crate::FileMeta,
    ) -> DeltaResult<Box<dyn EngineData>> {
        let parquet_metadata = DataFileMetadata::new(file_meta.clone(), 0); // num_records not needed for remove
        parquet_metadata.as_remove_record_batch()
    }

    /// Create metadata for existing file with deletion vector attached
    /// Does NOT write new parquet data - only creates metadata entries
    pub async fn create_dv_metadata_for_existing_file(
        &self,
        existing_file_path: &str,
        file_size: u64,
        modification_time: i64,
        num_records: usize,
        deleted_row_indices: &[u32],
        partition_values: HashMap<String, String>,
    ) -> DeltaResult<Box<dyn EngineData>> {
        // Create deletion vector from row indices
        let (dv_serialized_z85, dv_size_before_encoding, cardinality) =
            create_deletion_vector_z85(deleted_row_indices)?;

        let parquet_metadata = DataFileMetadata::for_existing_file(
            existing_file_path.to_string(),
            file_size,
            modification_time,
            num_records,
        );

        parquet_metadata.as_record_batch_with_dv(
            &partition_values,
            true, // data_change
            Some(dv_serialized_z85),
            Some(dv_size_before_encoding),
            Some(cardinality),
        )
    }

    /// Write new data and return metadata that reuses an existing file path
    /// Used when we want to "replace" a file at the exact same path
    pub async fn write_parquet_file_at_path(
        &self,
        target_file_path: &str, // Exact path to use
        base_path: &url::Url,   // Base directory
        data: Box<dyn EngineData>,
        partition_values: HashMap<String, String>,
        data_change: bool,
        dv_serialized: Option<String>,
        dv_size_before_encoding: Option<i32>,
        dv_cardinality: Option<i64>,
    ) -> DeltaResult<Box<dyn EngineData>> {
        let batch: Box<_> = ArrowEngineData::try_from_engine_data(data)?;
        let record_batch = batch.record_batch();

        let mut buffer = vec![];
        let mut writer = ArrowWriter::try_new(&mut buffer, record_batch.schema(), None)?;
        writer.write(record_batch)?;
        writer.close()?; // writer must be closed to write footer

        let size: u64 = buffer
            .len()
            .try_into()
            .map_err(|_| Error::generic("unable to convert usize to u64"))?;

        // Use the specified target file path instead of generating UUID
        let path = base_path.join(target_file_path)?;
        println!("delta-kernel-rs: Writing to specified path: {}", path);

        self.store
            .put(&Path::from_url_path(path.path())?, buffer.into())
            .await?;

        let metadata = self.store.head(&Path::from_url_path(path.path())?).await?;
        let modification_time = metadata.last_modified.timestamp_millis();
        if size != metadata.size {
            return Err(Error::generic(format!(
                "Size mismatch after writing parquet file: expected {}, got {}",
                size, metadata.size
            )));
        }

        let file_meta = FileMeta::new(path, modification_time, size);
        let num_records = record_batch.num_rows();
        let parquet_metadata = DataFileMetadata::new(file_meta, num_records);

        if let (Some(dv_z85), Some(dv_size), Some(dv_card)) =
            (dv_serialized, dv_size_before_encoding, dv_cardinality)
        {
            parquet_metadata.as_record_batch_with_dv(
                &partition_values,
                data_change,
                Some(dv_z85),
                Some(dv_size),
                Some(dv_card),
            )
        } else {
            parquet_metadata.as_record_batch(&partition_values, data_change)
        }
    }
}

impl<E: TaskExecutor> ParquetHandler for DefaultParquetHandler<E> {
    fn read_parquet_files(
        &self,
        files: &[FileMeta],
        physical_schema: SchemaRef,
        predicate: Option<PredicateRef>,
    ) -> DeltaResult<FileDataReadResultIterator> {
        if files.is_empty() {
            return Ok(Box::new(std::iter::empty()));
        }

        // get the first FileMeta to decide how to fetch the file.
        // NB: This means that every file in `FileMeta` _must_ have the same scheme or things will break
        // s3://    -> aws   (ParquetOpener)
        // nothing  -> local (ParquetOpener)
        // https:// -> assume presigned URL (and fetch without object_store)
        //   -> reqwest to get data
        //   -> parse to parquet
        // SAFETY: we did is_empty check above, this is ok.
        let file_opener: Box<dyn FileOpener> = if files[0].location.is_presigned() {
            Box::new(PresignedUrlOpener::new(
                1024,
                physical_schema.clone(),
                predicate,
            ))
        } else {
            Box::new(ParquetOpener::new(
                1024,
                physical_schema.clone(),
                predicate,
                self.store.clone(),
            ))
        };
        FileStream::new_async_read_iterator(
            self.task_executor.clone(),
            Arc::new(physical_schema.as_ref().try_into_arrow()?),
            file_opener,
            files,
            self.readahead,
        )
    }
}

/// Implements [`FileOpener`] for a parquet file
struct ParquetOpener {
    // projection: Arc<[usize]>,
    batch_size: usize,
    table_schema: SchemaRef,
    predicate: Option<PredicateRef>,
    limit: Option<usize>,
    store: Arc<DynObjectStore>,
}

impl ParquetOpener {
    pub(crate) fn new(
        batch_size: usize,
        table_schema: SchemaRef,
        predicate: Option<PredicateRef>,
        store: Arc<DynObjectStore>,
    ) -> Self {
        Self {
            batch_size,
            table_schema,
            predicate,
            limit: None,
            store,
        }
    }
}

impl FileOpener for ParquetOpener {
    fn open(&self, file_meta: FileMeta, _range: Option<Range<i64>>) -> DeltaResult<FileOpenFuture> {
        let path = Path::from_url_path(file_meta.location.path())?;
        let store = self.store.clone();

        let batch_size = self.batch_size;
        // let projection = self.projection.clone();
        let table_schema = self.table_schema.clone();
        let predicate = self.predicate.clone();
        let limit = self.limit;

        Ok(Box::pin(async move {
            let mut reader = {
                use object_store::ObjectStoreScheme;
                // HACK: unfortunately, `ParquetObjectReader` under the hood does a suffix range
                // request which isn't supported by Azure. For now we just detect if the URL is
                // pointing to azure and if so, do a HEAD request so we can pass in file size to the
                // reader which will cause the reader to avoid a suffix range request.
                // see also: https://github.com/delta-io/delta-kernel-rs/issues/968
                //
                // TODO(#1010): Note that we don't need this at all and can actually just _always_
                // do the `with_file_size` but need to (1) update our unit tests which often
                // hardcode size=0 and (2) update CDF execute which also hardcodes size=0.
                if let Ok((ObjectStoreScheme::MicrosoftAzure, _)) =
                    ObjectStoreScheme::parse(&file_meta.location)
                {
                    // also note doing HEAD then actual GET isn't atomic, and leaves us vulnerable
                    // to file changing between the two calls.
                    let meta = store.head(&path).await?;
                    ParquetObjectReader::new(store, path).with_file_size(meta.size)
                } else {
                    ParquetObjectReader::new(store, path)
                }
            };

            let metadata = ArrowReaderMetadata::load_async(&mut reader, Default::default()).await?;
            let parquet_schema = metadata.schema();
            let (indices, requested_ordering) =
                get_requested_indices(&table_schema, parquet_schema)?;
            let options = ArrowReaderOptions::new(); //.with_page_index(enable_page_index);
            let mut builder =
                ParquetRecordBatchStreamBuilder::new_with_options(reader, options).await?;
            if let Some(mask) = generate_mask(
                &table_schema,
                parquet_schema,
                builder.parquet_schema(),
                &indices,
            ) {
                builder = builder.with_projection(mask)
            }

            if let Some(ref predicate) = predicate {
                builder = builder.with_row_group_filter(predicate);
            }
            if let Some(limit) = limit {
                builder = builder.with_limit(limit)
            }

            let stream = builder.with_batch_size(batch_size).build()?;

            let stream = stream.map(move |rbr| fixup_parquet_read(rbr?, &requested_ordering));
            Ok(stream.boxed())
        }))
    }
}

/// Implements [`FileOpener`] for a opening a parquet file from a presigned URL
struct PresignedUrlOpener {
    batch_size: usize,
    predicate: Option<PredicateRef>,
    limit: Option<usize>,
    table_schema: SchemaRef,
    client: reqwest::Client,
}

impl PresignedUrlOpener {
    pub(crate) fn new(
        batch_size: usize,
        schema: SchemaRef,
        predicate: Option<PredicateRef>,
    ) -> Self {
        Self {
            batch_size,
            table_schema: schema,
            predicate,
            limit: None,
            client: reqwest::Client::new(),
        }
    }
}

impl FileOpener for PresignedUrlOpener {
    fn open(&self, file_meta: FileMeta, _range: Option<Range<i64>>) -> DeltaResult<FileOpenFuture> {
        let batch_size = self.batch_size;
        let table_schema = self.table_schema.clone();
        let predicate = self.predicate.clone();
        let limit = self.limit;
        let client = self.client.clone(); // uses Arc internally according to reqwest docs

        Ok(Box::pin(async move {
            // fetch the file from the interweb
            let reader = client.get(file_meta.location).send().await?.bytes().await?;
            let metadata = ArrowReaderMetadata::load(&reader, Default::default())?;
            let parquet_schema = metadata.schema();
            let (indices, requested_ordering) =
                get_requested_indices(&table_schema, parquet_schema)?;

            let options = ArrowReaderOptions::new();
            let mut builder =
                ParquetRecordBatchReaderBuilder::try_new_with_options(reader, options)?;
            if let Some(mask) = generate_mask(
                &table_schema,
                parquet_schema,
                builder.parquet_schema(),
                &indices,
            ) {
                builder = builder.with_projection(mask)
            }

            if let Some(ref predicate) = predicate {
                builder = builder.with_row_group_filter(predicate);
            }
            if let Some(limit) = limit {
                builder = builder.with_limit(limit)
            }

            let reader = builder.with_batch_size(batch_size).build()?;

            let stream = futures::stream::iter(reader);
            let stream = stream.map(move |rbr| fixup_parquet_read(rbr?, &requested_ordering));
            Ok(stream.boxed())
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::slice;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::arrow::array::{Array, RecordBatch};

    use crate::engine::arrow_conversion::TryIntoKernel as _;
    use crate::engine::arrow_data::ArrowEngineData;
    use crate::engine::default::executor::tokio::TokioBackgroundExecutor;
    use crate::EngineData;

    use itertools::Itertools;
    use object_store::{local::LocalFileSystem, memory::InMemory, ObjectStore};
    use url::Url;

    use crate::utils::test_utils::assert_result_error_with_message;

    use super::*;

    fn into_record_batch(
        engine_data: DeltaResult<Box<dyn EngineData>>,
    ) -> DeltaResult<RecordBatch> {
        engine_data
            .and_then(ArrowEngineData::try_from_engine_data)
            .map(Into::into)
    }

    #[tokio::test]
    async fn test_read_parquet_files() {
        let store = Arc::new(LocalFileSystem::new());

        let path = std::fs::canonicalize(PathBuf::from(
            "./tests/data/table-with-dv-small/part-00000-fae5310a-a37d-4e51-827b-c3d5516560ca-c000.snappy.parquet"
        )).unwrap();
        let url = url::Url::from_file_path(path).unwrap();
        let location = Path::from_url_path(url.path()).unwrap();
        let meta = store.head(&location).await.unwrap();

        let reader = ParquetObjectReader::new(store.clone(), location);
        let physical_schema = ParquetRecordBatchStreamBuilder::new(reader)
            .await
            .unwrap()
            .schema()
            .clone();

        let files = &[FileMeta {
            location: url.clone(),
            last_modified: meta.last_modified.timestamp(),
            size: meta.size,
        }];

        let handler = DefaultParquetHandler::new(store, Arc::new(TokioBackgroundExecutor::new()));
        let data: Vec<RecordBatch> = handler
            .read_parquet_files(
                files,
                Arc::new(physical_schema.try_into_kernel().unwrap()),
                None,
            )
            .unwrap()
            .map(into_record_batch)
            .try_collect()
            .unwrap();

        assert_eq!(data.len(), 1);
        assert_eq!(data[0].num_rows(), 10);
    }

    #[test]
    fn test_as_record_batch() {
        let location = Url::parse("file:///test_url").unwrap();
        let size = 1_000_000;
        let last_modified = 10000000000;
        let num_records = 10;
        let file_metadata = FileMeta::new(location.clone(), last_modified, size);
        let data_file_metadata = DataFileMetadata::new(file_metadata, num_records);
        let partition_values = HashMap::from([("partition1".to_string(), "a".to_string())]);
        let data_change = true;
        let actual = data_file_metadata
            .as_record_batch(&partition_values, data_change)
            .unwrap();
        let actual = ArrowEngineData::try_from_engine_data(actual).unwrap();

        let schema = Arc::new(
            crate::transaction::add_files_schema()
                .as_ref()
                .try_into_arrow()
                .unwrap(),
        );
        let mut partition_values_builder = MapBuilder::new(
            Some(MapFieldNames {
                entry: "key_value".to_string(),
                key: "key".to_string(),
                value: "value".to_string(),
            }),
            StringBuilder::new(),
            StringBuilder::new(),
        );
        partition_values_builder.keys().append_value("partition1");
        partition_values_builder.values().append_value("a");
        partition_values_builder.append(true).unwrap();
        let partition_values = partition_values_builder.finish();
        let expected = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![location.to_string()])),
                Arc::new(partition_values),
                Arc::new(Int64Array::from(vec![size as i64])),
                Arc::new(Int64Array::from(vec![last_modified])),
                Arc::new(BooleanArray::from(vec![data_change])),
                Arc::new(Int64Array::from(vec![num_records as i64])),
            ],
        )
        .unwrap();

        assert_eq!(actual.record_batch(), &expected);
    }

    #[tokio::test]
    async fn test_write_parquet() {
        let store = Arc::new(InMemory::new());
        let parquet_handler =
            DefaultParquetHandler::new(store.clone(), Arc::new(TokioBackgroundExecutor::new()));

        let data = Box::new(ArrowEngineData::new(
            RecordBatch::try_from_iter(vec![(
                "a",
                Arc::new(Int64Array::from(vec![1, 2, 3])) as Arc<dyn Array>,
            )])
            .unwrap(),
        ));

        let write_metadata = parquet_handler
            .write_parquet(&Url::parse("memory:///data/").unwrap(), data)
            .await
            .unwrap();

        let DataFileMetadata {
            file_meta:
                ref parquet_file @ FileMeta {
                    ref location,
                    last_modified,
                    size,
                },
            num_records,
        } = write_metadata;
        let expected_location = Url::parse("memory:///data/").unwrap();

        // head the object to get metadata
        let meta = store
            .head(&Path::from_url_path(location.path()).unwrap())
            .await
            .unwrap();
        let expected_size = meta.size;

        // check that last_modified is within 10s of now
        let now: i64 = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis()
            .try_into()
            .unwrap();

        let filename = location.path().split('/').next_back().unwrap();
        assert_eq!(&expected_location.join(filename).unwrap(), location);
        assert_eq!(expected_size, size);
        assert!(now - last_modified < 10_000);
        assert_eq!(num_records, 3);

        // check we can read back
        let path = Path::from_url_path(location.path()).unwrap();
        let reader = ParquetObjectReader::new(store.clone(), path);
        let physical_schema = ParquetRecordBatchStreamBuilder::new(reader)
            .await
            .unwrap()
            .schema()
            .clone();

        let data: Vec<RecordBatch> = parquet_handler
            .read_parquet_files(
                slice::from_ref(parquet_file),
                Arc::new(physical_schema.try_into_kernel().unwrap()),
                None,
            )
            .unwrap()
            .map(into_record_batch)
            .try_collect()
            .unwrap();

        assert_eq!(data.len(), 1);
        assert_eq!(data[0].num_rows(), 3);
    }

    #[tokio::test]
    async fn test_disallow_non_trailing_slash() {
        let store = Arc::new(InMemory::new());
        let parquet_handler =
            DefaultParquetHandler::new(store.clone(), Arc::new(TokioBackgroundExecutor::new()));

        let data = Box::new(ArrowEngineData::new(
            RecordBatch::try_from_iter(vec![(
                "a",
                Arc::new(Int64Array::from(vec![1, 2, 3])) as Arc<dyn Array>,
            )])
            .unwrap(),
        ));

        assert_result_error_with_message(
            parquet_handler
                .write_parquet(&Url::parse("memory:///data").unwrap(), data)
                .await,
            "Generic delta kernel error: Path must end with a trailing slash: memory:///data",
        );
    }
}
