use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateTableRequest {
    pub catalog_name: String,
    pub schema_name: String,
    pub name: String,
    pub table_type: TableType,
    pub data_source_format: DataSourceFormat,
    pub columns: Vec<ColumnInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub storage_location: Option<String>,
    #[serde(default)]
    pub properties: HashMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comment: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnInfo {
    pub name: String,
    pub type_text: String,
    pub type_json: String, // JSON string representation of the type
    pub type_name: ColumnTypeName,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub type_precision: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub type_scale: Option<i32>,
    pub position: i32,
    #[serde(default = "default_true")]
    pub nullable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comment: Option<String>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub metadata: HashMap<String, String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum TableType {
    Managed,
    External,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum DataSourceFormat {
    Delta,
    Parquet,
    Csv,
    Json,
    Avro,
    Orc,
    Text,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ColumnTypeName {
    Boolean,
    Byte,
    Short,
    Int,
    Long,
    Float,
    Double,
    Date,
    Timestamp,
    TimestampNtz,
    String,
    Binary,
    Decimal,
    Array,
    Struct,
    Map,
    Interval,
    Void,
    #[serde(rename = "USER_DEFINED_TYPE")]
    UserDefinedType,
}

impl ColumnTypeName {
    pub fn from_type_text(type_text: &str) -> Self {
        let upper = type_text.to_uppercase();
        match upper.as_str() {
            s if s.contains("BOOL") => Self::Boolean,
            s if s.contains("TINYINT") || s.contains("BYTE") => Self::Byte,
            s if s.contains("SMALLINT") || s.contains("SHORT") => Self::Short,
            s if s.contains("INT")
                && !s.contains("BIG")
                && !s.contains("SMALL")
                && !s.contains("TINY") =>
            {
                Self::Int
            }
            s if s.contains("BIGINT") || s.contains("LONG") => Self::Long,
            s if s.contains("FLOAT") || s.contains("REAL") => Self::Float,
            s if s.contains("DOUBLE") => Self::Double,
            s if s.contains("DATE") => Self::Date,
            s if s.contains("TIMESTAMP_NTZ") || s.contains("TIMESTAMP WITHOUT TIME ZONE") => {
                Self::TimestampNtz
            }
            s if s.contains("TIMESTAMP") => Self::Timestamp,
            s if s.contains("STRING")
                || s.contains("VARCHAR")
                || s.contains("CHAR")
                || s.contains("TEXT") =>
            {
                Self::String
            }
            s if s.contains("BINARY") || s.contains("VARBINARY") => Self::Binary,
            s if s.contains("DECIMAL") || s.contains("NUMERIC") => Self::Decimal,
            s if s.contains("ARRAY") => Self::Array,
            s if s.contains("STRUCT") => Self::Struct,
            s if s.contains("MAP") => Self::Map,
            s if s.contains("INTERVAL") => Self::Interval,
            s if s.contains("VOID") => Self::Void,
            _ => Self::String, // Default to string for unknown types
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_column_type_name_from_text() {
        assert!(matches!(
            ColumnTypeName::from_type_text("INT"),
            ColumnTypeName::Int
        ));
        assert!(matches!(
            ColumnTypeName::from_type_text("BIGINT"),
            ColumnTypeName::Long
        ));
        assert!(matches!(
            ColumnTypeName::from_type_text("VARCHAR(100)"),
            ColumnTypeName::String
        ));
        assert!(matches!(
            ColumnTypeName::from_type_text("DECIMAL(10,2)"),
            ColumnTypeName::Decimal
        ));
        assert!(matches!(
            ColumnTypeName::from_type_text("TIMESTAMP"),
            ColumnTypeName::Timestamp
        ));
    }

    #[test]
    fn test_serialization() {
        let col = ColumnInfo {
            name: "test_col".to_string(),
            type_text: "INT".to_string(),
            type_json: r#"{"type": "integer", "nullable": false}"#.to_string(),
            type_name: ColumnTypeName::Int,
            type_precision: None,
            type_scale: None,
            position: 0,
            nullable: false,
            comment: None,
            metadata: HashMap::new(),
        };

        let json = serde_json::to_string(&col).unwrap();
        assert!(json.contains("\"name\":\"test_col\""));
        assert!(json.contains("\"type_name\":\"INT\""));
        assert!(json.contains("\"type_json\""));
    }
}
