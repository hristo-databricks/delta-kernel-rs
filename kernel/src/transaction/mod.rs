use std::collections::HashSet;
use std::iter;
use std::sync::{Arc, LazyLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::actions::{
    get_log_add_schema, get_log_commit_info_schema, get_log_remove_schema, get_log_txn_schema,
};
use crate::actions::{CommitInfo, SetTransaction};
use crate::error::Error;
use crate::expressions::UnaryExpressionOp;
use crate::path::ParsedLogPath;
use crate::schema::{MapType, SchemaRef, StructField, StructType};
use crate::snapshot::Snapshot;
use crate::{
    DataType, DeltaResult, Engine, EngineData, Expression, ExpressionRef, IntoEngineData, Version,
};

use std::collections::HashMap;
use url::Url;

/// Operation to apply deletion vector to an existing file
#[derive(Debug, Clone)]
pub struct DeletionVectorOperation {
    pub file_path: String,                         // Existing parquet file path
    pub file_size: u64,                            // Original file size
    pub modification_time: i64,                    // Original modification time
    pub num_records: usize,                        // Total number of records in the file
    pub deleted_row_indices: Vec<u32>,             // Row indices to mark as deleted
    pub partition_values: HashMap<String, String>, // Partition values for the file
    pub existing_dv: Option<crate::actions::deletion_vector::DeletionVectorDescriptor>, // Existing deletion vector to preserve in REMOVE action
}

/// Builder for batch deletion vector operations
pub struct InPlaceDeletionVectorBuilder {
    operations: Vec<DeletionVectorOperation>,
}

impl InPlaceDeletionVectorBuilder {
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
        }
    }

    pub fn add_file_deletion(
        &mut self,
        file_path: String,
        file_size: u64,
        modification_time: i64,
        num_records: usize,
        deleted_rows: Vec<u32>,
        partition_values: HashMap<String, String>,
        existing_dv: Option<crate::actions::deletion_vector::DeletionVectorDescriptor>,
    ) -> &mut Self {
        self.operations.push(DeletionVectorOperation {
            file_path,
            file_size,
            modification_time,
            num_records,
            deleted_row_indices: deleted_rows,
            partition_values,
            existing_dv,
        });
        self
    }

    pub fn build(self) -> Vec<DeletionVectorOperation> {
        self.operations
    }
}

/// Decode a Z85-encoded deletion vector to extract row indices
/// Returns Vec<u32> of deleted row indices
fn decode_deletion_vector_z85(z85_encoded: &str) -> DeltaResult<Vec<u32>> {
    use roaring::RoaringTreemap;
    use z85::decode;

    // Decode the Z85 string
    let decoded_bytes = decode(z85_encoded)
        .map_err(|e| Error::generic(format!("Failed to decode Z85 string: {}", e)))?;

    // Skip the magic number (first 4 bytes)
    if decoded_bytes.len() < 4 {
        return Err(Error::generic("Decoded deletion vector too short"));
    }

    let data_bytes = &decoded_bytes[4..];

    // Deserialize RoaringTreemap
    let treemap = RoaringTreemap::deserialize_from(data_bytes)
        .map_err(|e| Error::generic(format!("Failed to deserialize RoaringTreemap: {}", e)))?;

    // Extract indices and convert u64 back to u32
    let indices: Vec<u32> = treemap.iter().map(|idx| idx as u32).collect();

    Ok(indices)
}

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

/// Create add metadata for existing file with deletion vector
fn create_add_metadata_with_dv(
    file_path: &str,
    file_size: u64,
    modification_time: i64,
    num_records: usize,
    partition_values: &HashMap<String, String>,
    dv_serialized_z85: String,
    dv_size_before_encoding: i32,
    cardinality: i64,
) -> DeltaResult<Box<dyn EngineData>> {
    use crate::arrow::array::builder::{MapBuilder, MapFieldNames, StringBuilder};
    use crate::arrow::array::{
        ArrayRef, BooleanArray, Int32Array, Int64Array, StringArray, StructArray,
    };
    use crate::arrow::datatypes::{DataType as ArrowDataType, Field, Fields};
    use crate::arrow::record_batch::RecordBatch;
    use crate::engine::arrow_conversion::TryIntoArrow;
    use crate::engine::arrow_data::ArrowEngineData;

    // Extract just filename from path for Delta format compatibility
    let filename = file_path.split('/').last().unwrap_or(file_path);
    let path = Arc::new(StringArray::from(vec![filename.to_string()]));

    // Create partition values map with properly configured value field
    let key_builder = StringBuilder::new();
    let val_builder = StringBuilder::new();
    let names = MapFieldNames {
        entry: "key_value".to_string(),
        key: "key".to_string(),
        value: "value".to_string(),
    };
    let mut builder = MapBuilder::new(Some(names), key_builder, val_builder);

    // Always append partition values even if empty
    for (k, v) in partition_values {
        builder.keys().append_value(k);
        builder.values().append_value(v);
    }
    builder.append(true)?;
    let partitions = Arc::new(builder.finish());

    let size = Arc::new(Int64Array::from(vec![file_size as i64]));
    let data_change = Arc::new(BooleanArray::from(vec![true]));
    let mod_time = Arc::new(Int64Array::from(vec![modification_time]));
    let num_records = Arc::new(Int64Array::from(vec![num_records as i64]));

    // Create deletion vector struct
    let dv_fields: Fields = vec![
        Arc::new(Field::new("storageType", ArrowDataType::Utf8, false)),
        Arc::new(Field::new("pathOrInlineDv", ArrowDataType::Utf8, false)),
        Arc::new(Field::new("offset", ArrowDataType::Int32, true)),
        Arc::new(Field::new("sizeInBytes", ArrowDataType::Int32, false)),
        Arc::new(Field::new("cardinality", ArrowDataType::Int64, false)),
    ]
    .into();

    let dv_cols: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec!["i"])), // inline DV
        Arc::new(StringArray::from(vec![dv_serialized_z85])),
        Arc::new(Int32Array::from(vec![None::<i32>])),
        Arc::new(Int32Array::from(vec![dv_size_before_encoding])),
        Arc::new(Int64Array::from(vec![cardinality])),
    ];

    let dv: Arc<StructArray> = Arc::new(StructArray::new(dv_fields, dv_cols, None));

    // Use the standard add_files_schema which now includes deletionVector
    let add_schema = add_files_schema();

    let batch = RecordBatch::try_new(
        Arc::new(add_schema.as_ref().try_into_arrow()?),
        vec![
            path,
            partitions,
            size,
            mod_time,
            data_change,
            num_records,
            dv,
        ],
    )?;

    Ok(Box::new(ArrowEngineData::new(batch)))
}

// This is the input schema for add_files - what engines provide
pub(crate) static ADD_FILES_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(StructType::new(vec![
        StructField::not_null("path", DataType::STRING),
        StructField::not_null(
            "partitionValues",
            MapType::new(DataType::STRING, DataType::STRING, true),
        ),
        StructField::not_null("size", DataType::LONG),
        StructField::not_null("modificationTime", DataType::LONG),
        StructField::not_null("dataChange", DataType::BOOLEAN),
        StructField::nullable("numRecords", DataType::LONG),
        // Support deletion vectors in the input
        StructField::nullable(
            "deletionVector",
            StructType::new(vec![
                StructField::not_null("storageType", DataType::STRING),
                StructField::not_null("pathOrInlineDv", DataType::STRING),
                StructField::nullable("offset", DataType::INTEGER),
                StructField::not_null("sizeInBytes", DataType::INTEGER),
                StructField::not_null("cardinality", DataType::LONG),
            ]),
        ),
    ]))
});

/// Schema for remove_files metadata including deletion vector support.
/// Must match the full Remove struct field order for proper transformation.
pub(crate) static REMOVE_FILES_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(StructType::new(vec![
        StructField::not_null("path", DataType::STRING),
        StructField::nullable("deletionTimestamp", DataType::LONG),
        StructField::not_null("dataChange", DataType::BOOLEAN),
        StructField::nullable("extendedFileMetadata", DataType::BOOLEAN),
        StructField::nullable(
            "partitionValues",
            MapType::new(DataType::STRING, DataType::STRING, true),
        ),
        StructField::nullable("size", DataType::LONG),
        StructField::nullable(
            "tags",
            MapType::new(DataType::STRING, DataType::STRING, false),
        ),
        StructField::nullable(
            "deletionVector",
            StructType::new(vec![
                StructField::not_null("storageType", DataType::STRING),
                StructField::not_null("pathOrInlineDv", DataType::STRING),
                StructField::nullable("offset", DataType::INTEGER),
                StructField::not_null("sizeInBytes", DataType::INTEGER),
                StructField::not_null("cardinality", DataType::LONG),
            ]),
        ),
        StructField::nullable("baseRowId", DataType::LONG),
        StructField::nullable("defaultRowCommitVersion", DataType::LONG),
    ]))
});

/// The schema that the [`Engine`]'s [`ParquetHandler`] is expected to use when reporting information about
/// a Parquet write operation back to Kernel.
///
/// Concretely, it is the expected schema for [`EngineData`] passed to [`add_files`], as it is the base
/// for constructing an add_file (and soon remove_file) action. Each row represents metadata about a
/// file to be added to the table. Kernel takes this information and extends it to the full add_file
/// action schema, adding additional fields (e.g., baseRowID) as necessary.
///
/// For now, Kernel only supports the number of records as a file statistic.
/// This will change in a future release.
///
/// [`add_files`]: crate::transaction::Transaction::add_files
/// [`ParquetHandler`]: crate::ParquetHandler
pub fn add_files_schema() -> &'static SchemaRef {
    &ADD_FILES_SCHEMA
}

pub fn remove_files_schema() -> &'static SchemaRef {
    &REMOVE_FILES_SCHEMA
}

pub(crate) static INTERMEDIATE_ADD_FILES_SCHEMA: LazyLock<SchemaRef> = LazyLock::new(|| {
    Arc::new(StructType::new(vec![
        StructField::not_null("path", DataType::STRING),
        StructField::not_null(
            "partitionValues",
            MapType::new(DataType::STRING, DataType::STRING, true),
        ),
        StructField::not_null("size", DataType::LONG),
        StructField::not_null("modificationTime", DataType::LONG),
        StructField::not_null("dataChange", DataType::BOOLEAN),
        StructField::nullable(
            "stats",
            DataType::struct_type(vec![StructField::nullable("numRecords", DataType::LONG)]),
        ),
        StructField::nullable(
            "tags",
            MapType::new(DataType::STRING, DataType::STRING, false),
        ),
        StructField::nullable(
            "deletionVector",
            StructType::new(vec![
                StructField::not_null("storageType", DataType::STRING),
                StructField::not_null("pathOrInlineDv", DataType::STRING),
                StructField::nullable("offset", DataType::INTEGER),
                StructField::not_null("sizeInBytes", DataType::INTEGER),
                StructField::not_null("cardinality", DataType::LONG),
            ]),
        ),
    ]))
});

fn intermediate_add_files_schema() -> &'static SchemaRef {
    &INTERMEDIATE_ADD_FILES_SCHEMA
}

/// A transaction represents an in-progress write to a table. After creating a transaction, changes
/// to the table may be staged via the transaction methods before calling `commit` to commit the
/// changes to the table.
///
/// # Examples
///
/// ```rust,ignore
/// // create a transaction
/// let mut txn = table.new_transaction(&engine)?;
/// // stage table changes (right now only commit info)
/// txn.commit_info(Box::new(ArrowEngineData::new(engine_commit_info)));
/// // commit! (consume the transaction)
/// txn.commit(&engine)?;
/// ```
pub struct Transaction {
    read_snapshot: Arc<Snapshot>,
    operation: Option<String>,
    engine_info: Option<String>,
    add_files_metadata: Vec<Box<dyn EngineData>>,
    remove_files_metadata: Vec<Box<dyn EngineData>>,
    // NB: hashmap would require either duplicating the appid or splitting SetTransaction
    // key/payload. HashSet requires Borrow<&str> with matching Eq, Ord, and Hash. Plus,
    // HashSet::insert drops the to-be-inserted value without returning the existing one, which
    // would make error messaging unnecessarily difficult. Thus, we keep Vec here and deduplicate in
    // the commit method.
    set_transactions: Vec<SetTransaction>,
    // commit-wide timestamp (in milliseconds since epoch) - used in ICT, `txn` action, etc. to
    // keep all timestamps within the same commit consistent.
    commit_timestamp: i64,
}

impl std::fmt::Debug for Transaction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&format!(
            "Transaction {{ read_snapshot version: {}, engine_info: {} }}",
            self.read_snapshot.version(),
            self.engine_info.is_some()
        ))
    }
}

impl Transaction {
    /// Create a new transaction from a snapshot. The snapshot will be used to read the current
    /// state of the table (e.g. to read the current version).
    ///
    /// Instead of using this API, the more typical (user-facing) API is
    /// [Snapshot::transaction](crate::snapshot::Snapshot::transaction) to create a transaction from
    /// a snapshot.
    pub(crate) fn try_new(snapshot: impl Into<Arc<Snapshot>>) -> DeltaResult<Self> {
        let read_snapshot = snapshot.into();

        // important! before a read/write to the table we must check it is supported
        read_snapshot
            .table_configuration()
            .ensure_write_supported()?;

        // TODO: unify all these into a (safer) `fn current_time_ms()`
        let commit_timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|d| i64::try_from(d.as_millis()).ok())
            .ok_or_else(|| Error::generic("Failed to get current time for commit_timestamp"))?;

        Ok(Transaction {
            read_snapshot,
            operation: None,
            engine_info: None,
            add_files_metadata: vec![],
            remove_files_metadata: vec![],
            set_transactions: vec![],
            commit_timestamp,
        })
    }

    /// Consume the transaction and commit it to the table. The result is a [CommitResult] which
    /// will include the failed transaction in case of a conflict so the user can retry.
    pub fn commit(self, engine: &dyn Engine) -> DeltaResult<CommitResult> {
        eprintln!(
            "DEBUG: Transaction commit called with {} add_files and {} remove_files",
            self.add_files_metadata.len(),
            self.remove_files_metadata.len()
        );
        // step 0: if there are txn(app_id, version) actions being committed, ensure that every
        // `app_id` is unique and create a row of `EngineData` for it.
        // TODO(zach): we currently do this in two passes - can we do it in one and still keep refs
        // in the HashSet?
        let mut app_ids = HashSet::new();
        if let Some(dup) = self
            .set_transactions
            .iter()
            .find(|t| !app_ids.insert(&t.app_id))
        {
            return Err(Error::generic(format!(
                "app_id {} already exists in transaction",
                dup.app_id
            )));
        }
        let set_transaction_actions = self
            .set_transactions
            .clone()
            .into_iter()
            .map(|txn| txn.into_engine_data(get_log_txn_schema().clone(), engine));

        // step one: construct the iterator of commit info + file actions we want to commit
        let commit_info = CommitInfo::new(
            self.commit_timestamp,
            self.operation.clone(),
            self.engine_info.clone(),
        );

        let commit_info_schema = get_log_commit_info_schema().clone();

        let commit_info_action = commit_info.into_engine_data(commit_info_schema, engine);
        let add_actions = generate_adds(engine, self.add_files_metadata.iter().map(|a| a.as_ref()));
        let remove_actions = generate_removes(
            engine,
            self.remove_files_metadata.iter().map(|a| a.as_ref()),
        );

        let actions = iter::once(commit_info_action)
            .chain(remove_actions)
            .chain(add_actions)
            .chain(set_transaction_actions);

        // step two: set new commit version (current_version + 1) and path to write
        let commit_version = self.read_snapshot.version() + 1;
        let commit_path =
            ParsedLogPath::new_commit(self.read_snapshot.table_root(), commit_version)?;

        // step three: commit the actions as a json file in the log
        let json_handler = engine.json_handler();
        eprintln!(
            "DEBUG: Attempting to write commit version {} to path {}",
            commit_version, commit_path.location
        );
        match json_handler.write_json_file(&commit_path.location, Box::new(actions), false) {
            Ok(()) => {
                eprintln!("DEBUG: Commit {} successful", commit_version);
                Ok(CommitResult::Committed {
                    version: commit_version,
                    post_commit_stats: PostCommitStats {
                        commits_since_checkpoint: self
                            .read_snapshot
                            .log_segment()
                            .commits_since_checkpoint()
                            + 1,
                        commits_since_log_compaction: self
                            .read_snapshot
                            .log_segment()
                            .commits_since_log_compaction_or_checkpoint()
                            + 1,
                    },
                })
            }
            Err(Error::FileAlreadyExists(_)) => {
                eprintln!("DEBUG: Commit {} failed with conflict", commit_version);
                Ok(CommitResult::Conflict(self, commit_version))
            }
            Err(e) => {
                eprintln!("DEBUG: Commit {} failed with error: {}", commit_version, e);
                Err(e)
            }
        }
    }

    /// Set the operation that this transaction is performing. This string will be persisted in the
    /// commit and visible to anyone who describes the table history.
    pub fn with_operation(mut self, operation: String) -> Self {
        self.operation = Some(operation);
        self
    }

    /// Set the engine info field of this transaction's commit info action. This field is optional.
    pub fn with_engine_info(mut self, engine_info: impl Into<String>) -> Self {
        self.engine_info = Some(engine_info.into());
        self
    }

    /// Include a SetTransaction (app_id and version) action for this transaction (with an optional
    /// `last_updated` timestamp).
    /// Note that each app_id can only appear once per transaction. That is, multiple app_ids with
    /// different versions are disallowed in a single transaction. If a duplicate app_id is
    /// included, the `commit` will fail (that is, we don't eagerly check app_id validity here).
    pub fn with_transaction_id(mut self, app_id: String, version: i64) -> Self {
        let set_transaction = SetTransaction::new(app_id, version, Some(self.commit_timestamp));
        self.set_transactions.push(set_transaction);
        self
    }

    // Generate the logical-to-physical transform expression which must be evaluated on every data
    // chunk before writing. At the moment, this is a transaction-wide expression.
    fn generate_logical_to_physical(&self) -> Expression {
        // for now, we just pass through all the columns except partition columns.
        // note this is _incorrect_ if table config deems we need partition columns.
        let partition_columns = &self.read_snapshot.metadata().partition_columns;
        let schema = self.read_snapshot.schema();
        let fields = schema
            .fields()
            .filter(|f| !partition_columns.contains(f.name()))
            .map(|f| Expression::column([f.name()]));
        Expression::struct_from(fields)
    }

    /// Get the write context for this transaction. At the moment, this is constant for the whole
    /// transaction.
    // Note: after we introduce metadata updates (modify table schema, etc.), we need to make sure
    // that engines cannot call this method after a metadata change, since the write context could
    // have invalid metadata.
    pub fn get_write_context(&self) -> WriteContext {
        let target_dir = self.read_snapshot.table_root();
        let snapshot_schema = self.read_snapshot.schema();
        let logical_to_physical = self.generate_logical_to_physical();
        WriteContext::new(
            target_dir.clone(),
            snapshot_schema,
            Arc::new(logical_to_physical),
        )
    }

    /// Add files to include in this transaction. This API generally enables the engine to
    /// add/append/insert data (files) to the table. Note that this API can be called multiple times
    /// to add multiple batches.
    ///
    /// The expected schema for `add_metadata` is given by [`add_files_schema`].
    pub fn add_files(&mut self, add_metadata: Box<dyn EngineData>) {
        self.add_files_metadata.push(add_metadata);
    }

    pub fn remove_files(&mut self, remove_metadata: Box<dyn EngineData>) {
        self.remove_files_metadata.push(remove_metadata);
    }

    /// Apply deletion vectors to existing files without rewriting data
    /// This creates remove/add actions that preserve file identity where possible
    pub fn apply_deletion_vectors_metadata(
        &mut self,
        deletion_operations: Vec<DeletionVectorOperation>,
    ) -> DeltaResult<()> {
        use chrono::Utc;

        eprintln!(
            "DEBUG: apply_deletion_vectors_metadata called with {} operations",
            deletion_operations.len()
        );

        if deletion_operations.is_empty() {
            eprintln!("DEBUG: No deletion operations, returning early");
            return Ok(());
        }

        let current_timestamp = Utc::now().timestamp_millis();

        for (idx, op) in deletion_operations.iter().enumerate() {
            eprintln!(
                "DEBUG: Processing deletion operation {}: file={}, {} row indices",
                idx,
                op.file_path,
                op.deleted_row_indices.len()
            );
            eprintln!("DEBUG: Row indices: {:?}", op.deleted_row_indices);

            // Create single remove metadata for this file
            // The REMOVE action must preserve the existing deletion vector if present
            self.remove_single_file(
                op.file_path.clone(),
                current_timestamp,
                true,
                op.existing_dv.clone(),
            )?;

            // Create deletion vector data for the new Add action
            // If there's an existing DV, merge its indices with the new ones
            let cumulative_indices = if let Some(ref existing_dv) = op.existing_dv {
                eprintln!(
                    "DEBUG: Merging existing DV indices with new indices for {}",
                    op.file_path
                );

                // Decode existing deletion vector to get indices
                let existing_indices = decode_deletion_vector_z85(&existing_dv.path_or_inline_dv)?;
                eprintln!("DEBUG: Existing DV indices: {:?}", existing_indices);
                eprintln!("DEBUG: New deletion indices: {:?}", op.deleted_row_indices);

                // Merge existing and new indices (remove duplicates)
                let mut all_indices = existing_indices;
                for &new_idx in &op.deleted_row_indices {
                    if !all_indices.contains(&new_idx) {
                        all_indices.push(new_idx);
                    }
                }
                all_indices.sort_unstable();
                eprintln!("DEBUG: Cumulative DV indices: {:?}", all_indices);
                all_indices
            } else {
                eprintln!(
                    "DEBUG: No existing DV, using new indices only for {}",
                    op.file_path
                );
                op.deleted_row_indices.clone()
            };

            let (dv_serialized_z85, dv_size_before_encoding, cardinality) =
                create_deletion_vector_z85(&cumulative_indices)?;

            eprintln!(
                "DEBUG: Created DV: cardinality={}, size_before_encoding={}",
                cardinality, dv_size_before_encoding
            );

            // Create add metadata with deletion vector manually
            let add_metadata = create_add_metadata_with_dv(
                &op.file_path,
                op.file_size,
                op.modification_time,
                op.num_records,
                &op.partition_values,
                dv_serialized_z85,
                dv_size_before_encoding,
                cardinality,
            )?;

            eprintln!("DEBUG: Created ADD metadata for file {}", op.file_path);
            self.add_files(add_metadata);
        }

        eprintln!("DEBUG: apply_deletion_vectors_metadata completed successfully");
        eprintln!(
            "DEBUG: Transaction now has {} add_files and {} remove_files",
            self.add_files_metadata.len(),
            self.remove_files_metadata.len()
        );
        Ok(())
    }

    /// Remove a single file with optional deletion vector
    pub fn remove_single_file(
        &mut self,
        file_path: String,
        timestamp: i64,
        data_change: bool,
        deletion_vector: Option<crate::actions::deletion_vector::DeletionVectorDescriptor>,
    ) -> DeltaResult<()> {
        use crate::arrow::array::{
            ArrayRef, BooleanArray, Int32Array, Int64Array, StringArray, StructArray,
        };
        use crate::arrow::datatypes::{DataType as ArrowDataType, Field, Fields};
        use crate::arrow::record_batch::RecordBatch;
        use crate::engine::arrow_conversion::TryIntoArrow;
        use crate::engine::arrow_data::ArrowEngineData;
        use std::sync::Arc;

        eprintln!(
            "DEBUG: remove_single_file called for {} with dv: {}",
            file_path,
            deletion_vector.is_some()
        );

        let remove_schema = remove_files_schema();

        // Create arrays for all 10 fields in Remove struct order:
        // 0: path (String, not null)
        let path_array = Arc::new(StringArray::from(vec![file_path]));

        // 1: deletionTimestamp (Int64, nullable)
        let timestamp_array = Arc::new(Int64Array::from(vec![Some(timestamp)]));

        // 2: dataChange (Boolean, not null)
        let data_change_array = Arc::new(BooleanArray::from(vec![data_change]));

        // 3: extendedFileMetadata (Boolean, nullable) - set to null
        let extended_metadata_array = Arc::new(BooleanArray::from(vec![None::<bool>]));

        // 4: partitionValues (Map, nullable) - set to null
        use crate::arrow::array::builder::{MapBuilder, MapFieldNames, StringBuilder};
        let key_builder = StringBuilder::new();
        let val_builder = StringBuilder::new();
        let names = MapFieldNames {
            entry: "key_value".to_string(),
            key: "key".to_string(),
            value: "value".to_string(),
        };
        let value_field = Arc::new(Field::new("value", ArrowDataType::Utf8, true)); // nullable=true for partitionValues
        let mut partition_builder =
            MapBuilder::new(Some(names), key_builder, val_builder).with_values_field(value_field);
        partition_builder.append(false)?; // append null map
        let partition_values_array = Arc::new(partition_builder.finish());

        // 5: size (Int64, nullable) - set to null
        let size_array = Arc::new(Int64Array::from(vec![None::<i64>]));

        // 6: tags (Map, nullable) - set to null
        let key_builder = StringBuilder::new();
        let val_builder = StringBuilder::new();
        let names = MapFieldNames {
            entry: "key_value".to_string(),
            key: "key".to_string(),
            value: "value".to_string(),
        };
        let value_field = Arc::new(Field::new("value", ArrowDataType::Utf8, false)); // nullable=false for tags
        let mut tags_builder =
            MapBuilder::new(Some(names), key_builder, val_builder).with_values_field(value_field);
        tags_builder.append(false)?; // append null map
        let tags_array = Arc::new(tags_builder.finish());

        // 7: deletionVector (Struct, nullable)
        let dv_array: ArrayRef = {
            let dv_fields: Fields = vec![
                Arc::new(Field::new("storageType", ArrowDataType::Utf8, false)),
                Arc::new(Field::new("pathOrInlineDv", ArrowDataType::Utf8, false)),
                Arc::new(Field::new("offset", ArrowDataType::Int32, true)),
                Arc::new(Field::new("sizeInBytes", ArrowDataType::Int32, false)),
                Arc::new(Field::new("cardinality", ArrowDataType::Int64, false)),
            ]
            .into();

            if let Some(dv) = &deletion_vector {
                // Include the actual deletion vector from the ADD action
                let dv_cols: Vec<ArrayRef> = vec![
                    Arc::new(StringArray::from(vec![dv.storage_type.clone()])),
                    Arc::new(StringArray::from(vec![dv.path_or_inline_dv.clone()])),
                    Arc::new(Int32Array::from(vec![dv.offset])),
                    Arc::new(Int32Array::from(vec![dv.size_in_bytes])),
                    Arc::new(Int64Array::from(vec![dv.cardinality])),
                ];

                Arc::new(StructArray::new(dv_fields, dv_cols, None)) // Non-null struct
            } else {
                // Create null deletion vector
                let dv_cols: Vec<ArrayRef> = vec![
                    Arc::new(StringArray::from(vec![""])),
                    Arc::new(StringArray::from(vec![""])),
                    Arc::new(Int32Array::from(vec![None::<i32>])),
                    Arc::new(Int32Array::from(vec![0i32])),
                    Arc::new(Int64Array::from(vec![0i64])),
                ];

                Arc::new(StructArray::new(
                    dv_fields,
                    dv_cols,
                    Some(crate::arrow::buffer::NullBuffer::from(vec![false])), // Mark the struct as null
                ))
            }
        };

        // 8: baseRowId (Int64, nullable) - set to null
        let base_row_id_array = Arc::new(Int64Array::from(vec![None::<i64>]));

        // 9: defaultRowCommitVersion (Int64, nullable) - set to null
        let default_row_commit_version_array = Arc::new(Int64Array::from(vec![None::<i64>]));

        let arrow_schema: Arc<crate::arrow::datatypes::Schema> =
            Arc::new(remove_schema.as_ref().try_into_arrow()?);

        let remove_batch = RecordBatch::try_new(
            arrow_schema,
            vec![
                path_array,
                timestamp_array,
                data_change_array,
                extended_metadata_array,
                partition_values_array,
                size_array,
                tags_array,
                dv_array,
                base_row_id_array,
                default_row_commit_version_array,
            ],
        )?;

        let remove_data = Box::new(ArrowEngineData::new(remove_batch));
        self.remove_files(remove_data);

        Ok(())
    }
}

/// Convert file metadata provided by the engine into protocol-compliant add actions.
fn generate_adds<'a>(
    engine: &dyn Engine,
    add_files_metadata: impl Iterator<Item = &'a dyn EngineData> + Send + 'a,
) -> impl Iterator<Item = DeltaResult<Box<dyn EngineData>>> + Send + 'a {
    let evaluation_handler = engine.evaluation_handler();
    let add_files_schema = add_files_schema();
    let intermediate_schema = intermediate_add_files_schema();
    let log_schema = get_log_add_schema();

    add_files_metadata.map(move |add_files_batch| {

        // Step 1: Transform to intermediate schema - keep deletionVector but transform numRecords into stats
        // Build expressions for each field in the intermediate schema
        // The intermediate schema expects: path, partitionValues, size, modificationTime, dataChange, stats, tags, deletionVector
        let intermediate_fields: Vec<Expression> = vec![
            Expression::column(["path"]),
            Expression::column(["partitionValues"]),
            Expression::column(["size"]),
            Expression::column(["modificationTime"]),
            Expression::column(["dataChange"]),
            // Transform numRecords into stats struct
            Expression::struct_from([Expression::column(["numRecords"])]),
            // tags is not in the input schema, so we create a null value
            Expression::null_literal(DataType::Map(Box::new(MapType::new(
                DataType::STRING,
                DataType::STRING,
                false,
            )))),
            Expression::column(["deletionVector"]),
        ];
        let intermediate_expr = Expression::struct_from(intermediate_fields);
        let intermediate_evaluator = evaluation_handler.new_expression_evaluator(
            add_files_schema.clone(),
            Arc::new(intermediate_expr),
            intermediate_schema.clone().into(),
        );
        let add_files_batch = intermediate_evaluator.evaluate(add_files_batch)?;

        // Step 2: Convert stats to JSON string and wrap in log structure
        let field_expressions: Vec<Expression> = intermediate_schema
            .fields()
            .map(|f| match f.name().as_str() {
                "stats" => {
                    Expression::unary(UnaryExpressionOp::ToJson, Expression::column([f.name()]))
                }
                _ => Expression::column([f.name()])
            })
            .collect();
        let adds_expr = Expression::struct_from([Expression::struct_from(field_expressions)]);
        let adds_evaluator = evaluation_handler.new_expression_evaluator(
            intermediate_schema.clone(),
            Arc::new(adds_expr),
            log_schema.clone().into(),
        );
        adds_evaluator.evaluate(add_files_batch.as_ref())
    })
}

fn generate_removes<'a>(
    engine: &dyn Engine,
    remove_files_metadata: impl Iterator<Item = &'a dyn EngineData> + Send + 'a,
) -> impl Iterator<Item = DeltaResult<Box<dyn EngineData>>> + Send + 'a {
    let evaluation_handler = engine.evaluation_handler();
    let remove_files_schema = remove_files_schema();
    let log_schema = get_log_remove_schema();

    remove_files_metadata.map(move |remove_files_batch| {
        let removes_expr = Expression::struct_from([Expression::struct_from(
            remove_files_schema
                .fields()
                .map(|f| Expression::column([f.name()])),
        )]);
        let removes_evaluator = evaluation_handler.new_expression_evaluator(
            remove_files_schema.clone(),
            Arc::new(removes_expr),
            log_schema.clone().into(),
        );
        removes_evaluator.evaluate(remove_files_batch)
    })
}

/// WriteContext is data derived from a [`Transaction`] that can be provided to writers in order to
/// write table data.
///
/// [`Transaction`]: struct.Transaction.html
pub struct WriteContext {
    target_dir: Url,
    schema: SchemaRef,
    logical_to_physical: ExpressionRef,
}

impl WriteContext {
    fn new(target_dir: Url, schema: SchemaRef, logical_to_physical: ExpressionRef) -> Self {
        WriteContext {
            target_dir,
            schema,
            logical_to_physical,
        }
    }

    pub fn target_dir(&self) -> &Url {
        &self.target_dir
    }

    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub fn logical_to_physical(&self) -> ExpressionRef {
        self.logical_to_physical.clone()
    }
}

/// Kernel exposes information about the state of the table that engines might want to use to
/// trigger actions like checkpointing or log compaction. This struct holds that information.
#[derive(Debug)]
pub struct PostCommitStats {
    /// The number of commits since this table has been checkpointed. Note that commit 0 is
    /// considered a checkpoint for the purposes of this computation.
    pub commits_since_checkpoint: u64,
    /// The number of commits since the log has been compacted on this table. Note that a checkpoint
    /// is considered a compaction for the purposes of this computation. Thus this is really the
    /// number of commits since a compaction OR a checkpoint.
    pub commits_since_log_compaction: u64,
}

/// Result of committing a transaction.
#[derive(Debug)]
pub enum CommitResult {
    /// The transaction was successfully committed.
    Committed {
        /// the version of the table that was just committed
        version: Version,
        /// The [`PostCommitStats`] for this transaction
        post_commit_stats: PostCommitStats,
    },
    /// This transaction conflicted with an existing version (at the version given). The transaction
    /// is returned so the caller can resolve the conflict (along with the version which
    /// conflicted).
    // TODO(zach): in order to make the returning of a transaction useful, we need to add APIs to
    // update the transaction to a new version etc.
    Conflict(Transaction, Version),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::MapType;

    // TODO: create a finer-grained unit tests for transactions (issue#1091)

    #[test]
    fn test_add_files_schema() {
        let schema = add_files_schema();
        let expected = StructType::new(vec![
            StructField::not_null("path", DataType::STRING),
            StructField::not_null(
                "partitionValues",
                MapType::new(DataType::STRING, DataType::STRING, true),
            ),
            StructField::not_null("size", DataType::LONG),
            StructField::not_null("modificationTime", DataType::LONG),
            StructField::not_null("dataChange", DataType::BOOLEAN),
            StructField::nullable("numRecords", DataType::LONG),
            StructField::nullable(
                "deletionVector",
                StructType::new(vec![
                    StructField::not_null("storageType", DataType::STRING),
                    StructField::not_null("pathOrInlineDv", DataType::STRING),
                    StructField::nullable("offset", DataType::INTEGER),
                    StructField::not_null("sizeInBytes", DataType::INTEGER),
                    StructField::not_null("cardinality", DataType::LONG),
                ]),
            ),
        ]);
        assert_eq!(*schema, expected.into());
    }
}
