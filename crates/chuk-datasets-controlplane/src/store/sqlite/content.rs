use anyhow::Result;
use async_trait::async_trait;

use super::SqliteStore;
use crate::store::{AddLocationOutcome, ContentRow, ContentStore, LocationRow};

#[async_trait]
impl ContentStore for SqliteStore {
    async fn upsert_content(&self, row: &ContentRow) -> Result<()> {
        // Verification never downgrades: 2run > sampled > single-dump.
        sqlx::query(
            "INSERT INTO content (content_sha, schema, manifest_jcs, envelope, verification)
             VALUES ($1, $2, $3, $4, $5)
             ON CONFLICT (content_sha) DO UPDATE SET verification = CASE
                 WHEN content.verification = 'verified-2run' THEN content.verification
                 WHEN excluded.verification = 'verified-2run' THEN excluded.verification
                 WHEN content.verification = 'verified-sampled' THEN content.verification
                 ELSE excluded.verification END",
        )
        .bind(&row.content_sha)
        .bind(&row.schema)
        .bind(&row.manifest_jcs)
        .bind(&row.envelope_json)
        .bind(&row.verification)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn content(&self, sha: &str) -> Result<Option<ContentRow>> {
        let row: Option<(String, String, String, String)> = sqlx::query_as(
            "SELECT schema, manifest_jcs, envelope, verification FROM content WHERE content_sha = $1",
        )
        .bind(sha)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|(schema, manifest_jcs, envelope_json, verification)| ContentRow {
            content_sha: sha.to_string(),
            schema,
            manifest_jcs,
            envelope_json,
            verification,
        }))
    }

    async fn content_exists(&self, sha: &str) -> Result<bool> {
        let row: (bool,) =
            sqlx::query_as("SELECT EXISTS (SELECT 1 FROM content WHERE content_sha = $1)")
                .bind(sha)
                .fetch_one(&self.pool)
                .await?;
        Ok(row.0)
    }

    async fn locations(&self, sha: &str) -> Result<Vec<LocationRow>> {
        let rows: Vec<(String, String, String, String)> = sqlx::query_as(
            "SELECT role, backend, uri, status FROM location WHERE content_sha = $1 ORDER BY id",
        )
        .bind(sha)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|(role, backend, uri, status)| LocationRow { role, backend, uri, status })
            .collect())
    }

    async fn add_location(&self, sha: &str, loc: &LocationRow) -> Result<AddLocationOutcome> {
        let res = sqlx::query(
            "INSERT INTO location (content_sha, role, backend, uri, status)
             VALUES ($1, $2, $3, $4, $5)",
        )
        .bind(sha)
        .bind(&loc.role)
        .bind(&loc.backend)
        .bind(&loc.uri)
        .bind(&loc.status)
        .execute(&self.pool)
        .await;
        match res {
            Ok(_) => Ok(AddLocationOutcome::Added),
            Err(sqlx::Error::Database(e)) if e.is_unique_violation() => {
                Ok(AddLocationOutcome::CanonicalConflict)
            }
            Err(e) => Err(e.into()),
        }
    }
}
