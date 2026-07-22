use anyhow::Result;
use async_trait::async_trait;

use super::PgStore;
use crate::store::{DatasetRow, DatasetStore, VersionRow};

#[async_trait]
impl DatasetStore for PgStore {
    async fn create_dataset(&self, row: &DatasetRow) -> Result<bool> {
        let res = sqlx::query(
            "INSERT INTO dataset (id, name, class, description) VALUES ($1, $2, $3, $4)
             ON CONFLICT (name) DO NOTHING",
        )
        .bind(&row.id)
        .bind(&row.name)
        .bind(&row.class)
        .bind(&row.description)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected() > 0)
    }

    async fn list_datasets(&self) -> Result<Vec<DatasetRow>> {
        let rows: Vec<(String, String, String, String)> = sqlx::query_as(
            "SELECT id, name, class, description FROM dataset ORDER BY name",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|(id, name, class, description)| DatasetRow { id, name, class, description })
            .collect())
    }

    async fn dataset_by_name(&self, name: &str) -> Result<Option<DatasetRow>> {
        let row: Option<(String, String, String, String)> = sqlx::query_as(
            "SELECT id, name, class, description FROM dataset WHERE name = $1",
        )
        .bind(name)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|(id, name, class, description)| DatasetRow { id, name, class, description }))
    }

    async fn versions_of(&self, dataset_id: &str) -> Result<Vec<VersionRow>> {
        let rows: Vec<(String, String, String, String, Option<String>, Option<String>, Option<String>)> =
            sqlx::query_as(
                "SELECT id, version_id, content_sha, provenance::text, derived_from, tokenizer_sha, lengths_sha
                 FROM dataset_version WHERE dataset_id = $1 ORDER BY created_at, id",
            )
            .bind(dataset_id)
            .fetch_all(&self.pool)
            .await?;
        Ok(rows
            .into_iter()
            .map(|(id, version_id, content_sha, provenance_json, derived_from, tokenizer_sha, lengths_sha)| {
                VersionRow { id, version_id, content_sha, provenance_json, derived_from, tokenizer_sha, lengths_sha }
            })
            .collect())
    }

    async fn register_version(&self, row: &VersionRow, dataset_id: &str) -> Result<bool> {
        let res = sqlx::query(
            "INSERT INTO dataset_version
               (id, dataset_id, version_id, content_sha, provenance, derived_from, tokenizer_sha, lengths_sha)
             VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7, $8)
             ON CONFLICT (dataset_id, version_id) DO NOTHING",
        )
        .bind(&row.id)
        .bind(dataset_id)
        .bind(&row.version_id)
        .bind(&row.content_sha)
        .bind(&row.provenance_json)
        .bind(&row.derived_from)
        .bind(&row.tokenizer_sha)
        .bind(&row.lengths_sha)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected() > 0)
    }

    async fn lengths_for_content(&self, content_sha: &str) -> Result<Option<String>> {
        let row: Option<(String,)> = sqlx::query_as(
            "SELECT lengths_sha FROM dataset_version
             WHERE content_sha = $1 AND lengths_sha IS NOT NULL
             ORDER BY created_at, id LIMIT 1",
        )
        .bind(content_sha)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|(sha,)| sha))
    }
}
