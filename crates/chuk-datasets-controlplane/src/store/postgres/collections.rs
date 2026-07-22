use anyhow::Result;
use async_trait::async_trait;

use super::PgStore;
use crate::store::{CollectionMemberRow, CollectionRow, CollectionStore};

#[async_trait]
impl CollectionStore for PgStore {
    async fn register_collection(
        &self,
        row: &CollectionRow,
        members: &[CollectionMemberRow],
    ) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        sqlx::query(
            "INSERT INTO collection (collection_sha, name, members_jcs) VALUES ($1, $2, $3)
             ON CONFLICT (collection_sha) DO NOTHING",
        )
        .bind(&row.collection_sha)
        .bind(&row.name)
        .bind(&row.members_jcs)
        .execute(&mut *tx)
        .await?;
        for m in members {
            sqlx::query(
                "INSERT INTO collection_member (collection_sha, idx, role, dataset_sha)
                 VALUES ($1, $2, $3, $4) ON CONFLICT DO NOTHING",
            )
            .bind(&row.collection_sha)
            .bind(m.idx as i32)
            .bind(&m.role)
            .bind(&m.dataset_sha)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    async fn collection(&self, sha: &str) -> Result<Option<CollectionRow>> {
        let row: Option<(Option<String>, String)> =
            sqlx::query_as("SELECT name, members_jcs FROM collection WHERE collection_sha = $1")
                .bind(sha)
                .fetch_optional(&self.pool)
                .await?;
        Ok(row.map(|(name, members_jcs)| CollectionRow {
            collection_sha: sha.to_string(),
            name,
            members_jcs,
        }))
    }

    async fn collection_members(&self, sha: &str) -> Result<Vec<CollectionMemberRow>> {
        let rows: Vec<(i32, String, String)> = sqlx::query_as(
            "SELECT idx, role, dataset_sha FROM collection_member
             WHERE collection_sha = $1 ORDER BY idx",
        )
        .bind(sha)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows
            .into_iter()
            .map(|(idx, role, dataset_sha)| CollectionMemberRow {
                idx: idx as i64,
                role,
                dataset_sha,
            })
            .collect())
    }
}
