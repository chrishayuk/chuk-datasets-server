//! Storage adapter seam, chuk-train style: one object-safe trait union over
//! cohesive per-domain traits, pluggable backends selected by URL scheme.
//!
//! `sqlite:` (local dev / tests, in-memory or file) and `postgres:` /
//! `postgresql:` (production — Neon) are the two backends. Each embeds its
//! own idempotent `CREATE TABLE IF NOT EXISTS` schema, applied at open —
//! the deployed app migrates itself on boot, so a deploy IS the migration
//! (spec §7.5: hand-written, additive-only).

mod ids;
pub mod postgres;
pub mod sqlite;
pub mod types;

use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;

pub use ids::sortable_id;
pub use postgres::PgStore;
pub use sqlite::SqliteStore;
pub use types::*;

const SCHEME_SQLITE: &str = "sqlite:";
const SCHEME_POSTGRES: &str = "postgres:";
const SCHEME_POSTGRESQL: &str = "postgresql:";

/// Datasets and their immutable versions (§4.1).
#[async_trait]
pub trait DatasetStore: Send + Sync {
    /// `false` if the name is already taken.
    async fn create_dataset(&self, row: &DatasetRow) -> Result<bool>;
    async fn list_datasets(&self) -> Result<Vec<DatasetRow>>;
    async fn dataset_by_name(&self, name: &str) -> Result<Option<DatasetRow>>;
    async fn versions_of(&self, dataset_id: &str) -> Result<Vec<VersionRow>>;
    /// `false` if (dataset, version_id) already exists — versions are immutable.
    async fn register_version(&self, row: &VersionRow, dataset_id: &str) -> Result<bool>;
    /// The lengths_sha of any version bound to this content, if one exists
    /// (earliest registration wins — deterministic for the planset gate).
    async fn lengths_for_content(&self, content_sha: &str) -> Result<Option<String>>;
}

/// Content records: one row per distinct identity, §4.1 dedup semantics.
#[async_trait]
pub trait ContentStore: Send + Sync {
    /// Insert-if-absent; on conflict the verification tier upgrades but
    /// never downgrades (verified-2run > verified-sampled > single-dump).
    async fn upsert_content(&self, row: &ContentRow) -> Result<()>;
    async fn content(&self, sha: &str) -> Result<Option<ContentRow>>;
    async fn content_exists(&self, sha: &str) -> Result<bool>;
    async fn locations(&self, sha: &str) -> Result<Vec<LocationRow>>;
    async fn add_location(&self, sha: &str, loc: &LocationRow) -> Result<AddLocationOutcome>;
}

/// BatchPlans + PlanSets (§4.3). Plans are pure identities: register is
/// idempotent. PlanSets are named factorials whose members are plans.
#[async_trait]
pub trait PlanStore: Send + Sync {
    async fn register_plan(&self, row: &PlanRow) -> Result<()>;
    async fn plan(&self, plan_sha: &str) -> Result<Option<PlanRow>>;
    /// `false` if the planset name is already taken.
    async fn register_planset(&self, row: &PlansetRow) -> Result<bool>;
    async fn planset(&self, id: &str) -> Result<Option<PlansetRow>>;
    /// Member plan shas, in registration order.
    async fn planset_plans(&self, id: &str) -> Result<Vec<String>>;
}

/// Collections (§4.6). Members ride with the row, ordered.
#[async_trait]
pub trait CollectionStore: Send + Sync {
    async fn register_collection(
        &self,
        row: &CollectionRow,
        members: &[CollectionMemberRow],
    ) -> Result<()>;
    async fn collection(&self, sha: &str) -> Result<Option<CollectionRow>>;
    async fn collection_members(&self, sha: &str) -> Result<Vec<CollectionMemberRow>>;
}

/// API keys (§6): sha256-stored, scoped, revocable.
#[async_trait]
pub trait AuthStore: Send + Sync {
    async fn any_active_keys(&self) -> Result<bool>;
    /// Scopes of an active (non-revoked) key, by sha256 of the presented token.
    async fn key_scopes(&self, key_sha256: &str) -> Result<Option<Vec<String>>>;
    async fn create_api_key(&self, row: &ApiKeyRow) -> Result<()>;
}

/// The object-safe union every backend provides. Callers hold
/// `Arc<dyn Store>`; every sub-trait method is callable on it.
pub trait Store:
    DatasetStore + ContentStore + PlanStore + CollectionStore + AuthStore
{
}

impl<T: DatasetStore + ContentStore + PlanStore + CollectionStore + AuthStore> Store for T {}

/// Open a store by URL scheme and apply its schema.
pub async fn open(url: &str) -> Result<Arc<dyn Store>> {
    if url.starts_with(SCHEME_SQLITE) {
        Ok(Arc::new(SqliteStore::open(url).await?))
    } else if url.starts_with(SCHEME_POSTGRES) || url.starts_with(SCHEME_POSTGRESQL) {
        Ok(Arc::new(PgStore::open(url).await?))
    } else {
        anyhow::bail!(
            "unsupported store URL scheme (want sqlite:, postgres:, or postgresql:): {url}"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn open_rejects_unknown_scheme() {
        let err = open("redis://nope").await.err().unwrap();
        assert!(err.to_string().contains("unsupported store URL scheme"));
    }

    #[tokio::test]
    async fn open_dispatches_sqlite() {
        let store = open("sqlite::memory:").await.unwrap();
        assert!(!store.any_active_keys().await.unwrap());
    }
}
