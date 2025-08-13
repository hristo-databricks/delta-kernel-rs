use crate::client::UCClient;
use crate::error::Result;
use crate::models::credentials::{AwsTempCredentials, Operation, TemporaryTableCredentials};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime};
use tokio::sync::RwLock;

/// Credential provider for Unity Catalog managed tables
#[derive(Clone)]
pub struct UCCredentialProvider {
    client: Arc<UCClient>,
    // Cache credentials for tables to avoid repeated API calls
    cache: Arc<RwLock<HashMap<String, CachedCredentials>>>,
}

#[derive(Clone)]
struct CachedCredentials {
    credentials: TemporaryTableCredentials,
    expiration: SystemTime,
}

impl UCCredentialProvider {
    pub fn new(client: Arc<UCClient>) -> Self {
        Self {
            client,
            cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Get credentials for reading from a table
    pub async fn get_read_credentials(
        &self,
        table_full_name: &str,
    ) -> Result<TemporaryTableCredentials> {
        self.get_credentials(table_full_name, Operation::Read).await
    }

    /// Get credentials for writing to a table
    pub async fn get_write_credentials(
        &self,
        table_full_name: &str,
    ) -> Result<TemporaryTableCredentials> {
        self.get_credentials(table_full_name, Operation::Write)
            .await
    }

    /// Get credentials for a specific operation on a table
    pub async fn get_credentials(
        &self,
        table_full_name: &str,
        operation: Operation,
    ) -> Result<TemporaryTableCredentials> {
        // Check cache first
        let cache_key = format!("{}-{:?}", table_full_name, operation);

        // Try to get from cache
        {
            let cache = self.cache.read().await;
            if let Some(cached) = cache.get(&cache_key) {
                // Check if credentials are still valid (with 5 minute buffer)
                let now = SystemTime::now();
                let buffer = Duration::from_secs(300); // 5 minutes

                if cached.expiration > now + buffer {
                    return Ok(cached.credentials.clone());
                }
            }
        }

        // Fetch new credentials from Unity Catalog
        let credentials = self
            .client
            .get_credentials(table_full_name, operation)
            .await?;

        // Calculate expiration time based on credentials
        let expiration = self.calculate_expiration(&credentials);

        // Update cache
        {
            let mut cache = self.cache.write().await;
            cache.insert(
                cache_key,
                CachedCredentials {
                    credentials: credentials.clone(),
                    expiration,
                },
            );
        }

        Ok(credentials)
    }

    /// Clear the credential cache
    pub async fn clear_cache(&self) {
        let mut cache = self.cache.write().await;
        cache.clear();
    }

    /// Clear cached credentials for a specific table
    pub async fn clear_table_cache(&self, table_full_name: &str) {
        let mut cache = self.cache.write().await;
        // Remove all entries for this table (both read and write)
        cache.retain(|key, _| !key.starts_with(table_full_name));
    }

    /// Calculate expiration time from credentials
    fn calculate_expiration(&self, credentials: &TemporaryTableCredentials) -> SystemTime {
        // Use the expiration_time from credentials (milliseconds since epoch)
        SystemTime::UNIX_EPOCH + Duration::from_millis(credentials.expiration_time as u64)
    }
}

/// Configure object store with Unity Catalog credentials
pub fn configure_object_store_with_credentials(
    mut config: HashMap<String, String>,
    credentials: &TemporaryTableCredentials,
) -> HashMap<String, String> {
    // Configure AWS credentials if present
    if let Some(aws) = &credentials.aws_temp_credentials {
        config.insert("aws_access_key_id".to_string(), aws.access_key_id.clone());
        config.insert(
            "aws_secret_access_key".to_string(),
            aws.secret_access_key.clone(),
        );
        config.insert("aws_session_token".to_string(), aws.session_token.clone());
    }

    config
}

/// Get storage configuration for a Unity Catalog managed table
pub async fn get_storage_config_for_table(
    provider: &UCCredentialProvider,
    table_full_name: &str,
    operation: Operation,
) -> Result<HashMap<String, String>> {
    let credentials = provider.get_credentials(table_full_name, operation).await?;
    let config = HashMap::new();
    Ok(configure_object_store_with_credentials(
        config,
        &credentials,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_configure_object_store() {
        let aws_creds = AwsTempCredentials {
            access_key_id: "test-key".to_string(),
            secret_access_key: "test-secret".to_string(),
            session_token: "test-token".to_string(),
        };

        let credentials = TemporaryTableCredentials {
            aws_temp_credentials: Some(aws_creds),
            azure_user_delegation_sas: None,
            gcp_oauth_token: None,
            expiration_time: 1234567890000,
            url: "s3://test-bucket/path".to_string(),
        };

        let config = configure_object_store_with_credentials(HashMap::new(), &credentials);

        assert_eq!(config.get("aws_access_key_id").unwrap(), "test-key");
        assert_eq!(config.get("aws_secret_access_key").unwrap(), "test-secret");
        assert_eq!(config.get("aws_session_token").unwrap(), "test-token");
    }
}
