use anyhow::Result;
use async_trait::async_trait;

use super::PgStore;
use crate::store::{ApiKeyRow, AuthStore};

#[async_trait]
impl AuthStore for PgStore {
    async fn any_active_keys(&self) -> Result<bool> {
        let row: (bool,) =
            sqlx::query_as("SELECT EXISTS (SELECT 1 FROM api_key WHERE revoked_at IS NULL)")
                .fetch_one(&self.pool)
                .await?;
        Ok(row.0)
    }

    async fn key_scopes(&self, key_sha256: &str) -> Result<Option<Vec<String>>> {
        let row: Option<(String,)> = sqlx::query_as(
            "SELECT scopes::text FROM api_key WHERE key_sha256 = $1 AND revoked_at IS NULL",
        )
        .bind(key_sha256)
        .fetch_optional(&self.pool)
        .await?;
        match row {
            None => Ok(None),
            Some((scopes_json,)) => Ok(Some(serde_json::from_str(&scopes_json)?)),
        }
    }

    async fn create_api_key(&self, row: &ApiKeyRow) -> Result<()> {
        sqlx::query(
            "INSERT INTO api_key (id, name, key_sha256, scopes, created_by)
             VALUES ($1, $2, $3, $4::jsonb, $5)",
        )
        .bind(&row.id)
        .bind(&row.name)
        .bind(&row.key_sha256)
        .bind(serde_json::to_string(&row.scopes)?)
        .bind(&row.created_by)
        .execute(&self.pool)
        .await?;
        Ok(())
    }
}
