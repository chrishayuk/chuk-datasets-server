//! The frozen hashed forms of spec §4: manifest core (`chuk-manifest-core-1`),
//! plan params (`chuk-plan-params-1`), and collections (`chuk-collection-1`).
//!
//! These schemas are identity spaces: they never change after first release.
//! Evolution happens by minting a `-2` schema, never by amending `-1`.
//! Everything evolvable (provenance, verification tier, display metadata)
//! lives in unhashed envelopes outside this module.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::jcs::{to_jcs, CanonError};

pub const MANIFEST_CORE_SCHEMA: &str = "chuk-manifest-core-1";
pub const PLAN_PARAMS_SCHEMA: &str = "chuk-plan-params-1";
pub const COLLECTION_SCHEMA: &str = "chuk-collection-1";
pub const LENGTH_CACHE_SCHEMA: &str = "chuk-length-cache-1";

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum IdentityError {
    #[error("canonicalization failed: {0}")]
    Canon(#[from] CanonError),
    #[error("schema tag mismatch: expected {expected}, got {got}")]
    SchemaMismatch { expected: &'static str, got: String },
    #[error("field {field} is not a sha256 hex digest: {value}")]
    BadSha { field: &'static str, value: String },
    #[error("field {field} is not a canonical decimal string: {value}")]
    BadDecimal { field: &'static str, value: String },
    #[error("manifest core has no shards")]
    EmptyManifest,
    #[error("collection has no members")]
    EmptyCollection,
    #[error("serialization failed: {0}")]
    Serialize(String),
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Canonical decimal string per §4.0: no sign, no leading zeros (except "0").
pub fn is_canonical_decimal(s: &str) -> bool {
    match s.as_bytes() {
        [] => false,
        [b'0'] => true,
        [b'1'..=b'9', rest @ ..] => rest.iter().all(u8::is_ascii_digit),
        _ => false,
    }
}

fn check_sha(field: &'static str, value: &str) -> Result<(), IdentityError> {
    if is_sha256_hex(value) {
        Ok(())
    } else {
        Err(IdentityError::BadSha { field, value: value.to_string() })
    }
}

fn check_decimal(field: &'static str, value: &str) -> Result<(), IdentityError> {
    if is_canonical_decimal(value) {
        Ok(())
    } else {
        Err(IdentityError::BadDecimal { field, value: value.to_string() })
    }
}

fn hash_frozen<T: Serialize>(value: &T) -> Result<(String, String), IdentityError> {
    let v = serde_json::to_value(value).map_err(|e| IdentityError::Serialize(e.to_string()))?;
    let jcs = to_jcs(&v)?;
    let sha = sha256_hex(jcs.as_bytes());
    Ok((jcs, sha))
}

// ---------------------------------------------------------------------------
// Manifest core (§4.1)
// ---------------------------------------------------------------------------

/// One shard: sha256 of its bytes, size in bytes, offset of its first
/// sequence in the version's global sequence order. Sizes and offsets are
/// decimal strings per §4.0 (they can exceed 2^53−1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardEntry {
    pub sha256: String,
    pub size: String,
    pub offset: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestCore {
    pub schema: String,
    pub shards: Vec<ShardEntry>,
}

impl ManifestCore {
    pub fn new(shards: Vec<ShardEntry>) -> Self {
        Self { schema: MANIFEST_CORE_SCHEMA.to_string(), shards }
    }

    pub fn validate(&self) -> Result<(), IdentityError> {
        if self.schema != MANIFEST_CORE_SCHEMA {
            return Err(IdentityError::SchemaMismatch {
                expected: MANIFEST_CORE_SCHEMA,
                got: self.schema.clone(),
            });
        }
        if self.shards.is_empty() {
            return Err(IdentityError::EmptyManifest);
        }
        for shard in &self.shards {
            check_sha("shards[].sha256", &shard.sha256)?;
            check_decimal("shards[].size", &shard.size)?;
            check_decimal("shards[].offset", &shard.offset)?;
        }
        Ok(())
    }

    /// `(canonical JCS bytes, content_sha)`. The JCS string is what the
    /// catalog stores verbatim; the sha is the version's identity.
    pub fn canonical(&self) -> Result<(String, String), IdentityError> {
        self.validate()?;
        hash_frozen(self)
    }

    pub fn content_sha(&self) -> Result<String, IdentityError> {
        Ok(self.canonical()?.1)
    }
}

// ---------------------------------------------------------------------------
// Plan params (§4.3)
// ---------------------------------------------------------------------------

fn empty_object() -> serde_json::Value {
    serde_json::Value::Object(serde_json::Map::new())
}

/// Plan identity covers everything that determines batch *order*.
/// Run extent (epochs / token budget consumed) is deliberately absent: the
/// batch sequence is unbounded and prefix-compatible; extent lives on the run.
///
/// `params` holds the algorithm-specific knobs (e.g. chuk-mlx-token-budget's
/// `token_budget`/`bucket_edges`/`drop_last`/`interleave`) and is hashed with
/// everything else; its shape is owned by the named algorithm version and
/// validated by the algorithm crate, not here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanParams {
    pub schema: String,
    /// content_sha of the tokenized derived dataset version.
    pub dataset: String,
    /// Redundant with dataset lineage; kept for joins (tokbench scheme).
    pub tokenizer: String,
    /// `name@semver`, e.g. `chuk-mlx-token-budget@1.0.0`.
    pub algorithm: String,
    /// u64 seed as a decimal string (§4.0).
    pub seed: String,
    /// Algorithm-specific knobs; must be a JSON object obeying §4.0.
    #[serde(default = "empty_object")]
    pub params: serde_json::Value,
}

impl PlanParams {
    pub fn validate(&self) -> Result<(), IdentityError> {
        if self.schema != PLAN_PARAMS_SCHEMA {
            return Err(IdentityError::SchemaMismatch {
                expected: PLAN_PARAMS_SCHEMA,
                got: self.schema.clone(),
            });
        }
        check_sha("dataset", &self.dataset)?;
        check_sha("tokenizer", &self.tokenizer)?;
        check_decimal("seed", &self.seed)?;
        if !self.params.is_object() {
            return Err(IdentityError::Serialize("params must be a JSON object".into()));
        }
        Ok(())
    }

    pub fn canonical(&self) -> Result<(String, String), IdentityError> {
        self.validate()?;
        hash_frozen(self)
    }

    pub fn plan_sha(&self) -> Result<String, IdentityError> {
        Ok(self.canonical()?.1)
    }
}

// ---------------------------------------------------------------------------
// Collections (§4.6)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollectionMember {
    /// e.g. `pretrain | midtrain | eval | probe`.
    pub role: String,
    /// content_sha of a cataloged version. Pinned, never floating.
    pub dataset: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollectionCore {
    pub schema: String,
    /// Ordered: member order is part of the hash (§5: order is content).
    pub members: Vec<CollectionMember>,
}

impl CollectionCore {
    pub fn new(members: Vec<CollectionMember>) -> Self {
        Self { schema: COLLECTION_SCHEMA.to_string(), members }
    }

    pub fn validate(&self) -> Result<(), IdentityError> {
        if self.schema != COLLECTION_SCHEMA {
            return Err(IdentityError::SchemaMismatch {
                expected: COLLECTION_SCHEMA,
                got: self.schema.clone(),
            });
        }
        if self.members.is_empty() {
            return Err(IdentityError::EmptyCollection);
        }
        for m in &self.members {
            check_sha("members[].dataset", &m.dataset)?;
        }
        Ok(())
    }

    pub fn canonical(&self) -> Result<(String, String), IdentityError> {
        self.validate()?;
        hash_frozen(self)
    }

    pub fn collection_sha(&self) -> Result<String, IdentityError> {
        Ok(self.canonical()?.1)
    }
}

// ---------------------------------------------------------------------------
// Length caches (§4.2 / determinism doc)
// ---------------------------------------------------------------------------

/// The sample-order + lengths artifact the token-budget algorithm consumes.
/// Row order is identity (proven by the determinism suite: permuting rows
/// permutes batches), so the ordered list is the hashed form — the chuk-mlx
/// dict-insertion-order contract made content-addressed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LengthCacheCore {
    pub schema: String,
    /// Lengths depend on the tokenizer; pinned for the tokbench join.
    pub tokenizer: String,
    /// Ordered `[sample_id, length]` pairs.
    pub samples: Vec<(String, u64)>,
}

impl LengthCacheCore {
    pub fn new(tokenizer: String, samples: Vec<(String, u64)>) -> Self {
        Self { schema: LENGTH_CACHE_SCHEMA.to_string(), tokenizer, samples }
    }

    pub fn validate(&self) -> Result<(), IdentityError> {
        if self.schema != LENGTH_CACHE_SCHEMA {
            return Err(IdentityError::SchemaMismatch {
                expected: LENGTH_CACHE_SCHEMA,
                got: self.schema.clone(),
            });
        }
        check_sha("tokenizer", &self.tokenizer)?;
        if self.samples.is_empty() {
            return Err(IdentityError::Serialize("length cache has no samples".into()));
        }
        let mut seen = std::collections::HashSet::with_capacity(self.samples.len());
        for (id, _) in &self.samples {
            if id.is_empty() {
                return Err(IdentityError::Serialize("empty sample_id".into()));
            }
            if !seen.insert(id.as_str()) {
                return Err(IdentityError::Serialize(format!("duplicate sample_id '{id}'")));
            }
        }
        Ok(())
    }

    pub fn canonical(&self) -> Result<(String, String), IdentityError> {
        self.validate()?;
        hash_frozen(self)
    }

    pub fn lengths_sha(&self) -> Result<String, IdentityError> {
        Ok(self.canonical()?.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shard(n: u8) -> ShardEntry {
        ShardEntry {
            sha256: hex::encode([n; 32]),
            size: "1048576".into(),
            offset: "0".into(),
        }
    }

    #[test]
    fn manifest_identity_is_stable() {
        let m = ManifestCore::new(vec![shard(1), shard(2)]);
        let (jcs, sha) = m.canonical().unwrap();
        // Golden vector: any change to canonicalization or the frozen schema
        // breaks this test — that is the point. Do not update it casually.
        assert_eq!(
            jcs,
            format!(
                r#"{{"schema":"chuk-manifest-core-1","shards":[{{"offset":"0","sha256":"{}","size":"1048576"}},{{"offset":"0","sha256":"{}","size":"1048576"}}]}}"#,
                hex::encode([1u8; 32]),
                hex::encode([2u8; 32]),
            )
        );
        assert_eq!(sha, sha256_hex(jcs.as_bytes()));
        // Shard order is content: swapping shards changes identity.
        let swapped = ManifestCore::new(vec![shard(2), shard(1)]);
        assert_ne!(swapped.content_sha().unwrap(), sha);
    }

    #[test]
    fn manifest_rejects_bad_fields() {
        let mut m = ManifestCore::new(vec![shard(1)]);
        m.shards[0].size = "007".into();
        assert!(matches!(m.validate(), Err(IdentityError::BadDecimal { .. })));
        let mut m = ManifestCore::new(vec![shard(1)]);
        m.shards[0].sha256 = "ABCD".into();
        assert!(matches!(m.validate(), Err(IdentityError::BadSha { .. })));
        assert!(matches!(
            ManifestCore::new(vec![]).validate(),
            Err(IdentityError::EmptyManifest)
        ));
    }

    fn plan() -> PlanParams {
        PlanParams {
            schema: PLAN_PARAMS_SCHEMA.into(),
            dataset: hex::encode([3u8; 32]),
            tokenizer: hex::encode([4u8; 32]),
            algorithm: "chuk-mlx-token-budget@1.0.0".into(),
            seed: "0".into(),
            params: serde_json::json!({ "token_budget": 4096, "drop_last": true }),
        }
    }

    #[test]
    fn plan_sha_covers_order_not_extent() {
        let p = plan();
        let sha = p.plan_sha().unwrap();
        let mut p2 = p.clone();
        p2.seed = "1".into();
        assert_ne!(p2.plan_sha().unwrap(), sha);
        let mut p3 = p.clone();
        p3.params = serde_json::json!({ "token_budget": 2048, "drop_last": true });
        assert_ne!(p3.plan_sha().unwrap(), sha, "algorithm params are identity");
        // There is no extent field: epochs consumed live on the run.
        let (jcs, _) = p.canonical().unwrap();
        assert!(!jcs.contains("epochs"));
    }

    #[test]
    fn plan_rejects_non_decimal_seed_and_non_object_params() {
        let mut p = plan();
        p.seed = "0x1234".into();
        assert!(matches!(p.validate(), Err(IdentityError::BadDecimal { .. })));
        let mut p = plan();
        p.params = serde_json::json!([1, 2]);
        assert!(p.validate().is_err());
        // Floats in params are refused at hash time (§4.0).
        let mut p = plan();
        p.params = serde_json::json!({ "ratio": 0.5 });
        assert!(p.canonical().is_err());
    }

    #[test]
    fn length_cache_row_order_is_identity() {
        let a = LengthCacheCore::new(
            hex::encode([7u8; 32]),
            vec![("s0".into(), 10), ("s1".into(), 20)],
        );
        let b = LengthCacheCore::new(
            hex::encode([7u8; 32]),
            vec![("s1".into(), 20), ("s0".into(), 10)],
        );
        assert_ne!(a.lengths_sha().unwrap(), b.lengths_sha().unwrap());
        assert_eq!(a.lengths_sha().unwrap(), a.clone().lengths_sha().unwrap());
        // Golden JCS form: pairs serialize as [id, len] arrays.
        let (jcs, _) = a.canonical().unwrap();
        assert_eq!(
            jcs,
            format!(
                r#"{{"samples":[["s0",10],["s1",20]],"schema":"chuk-length-cache-1","tokenizer":"{}"}}"#,
                hex::encode([7u8; 32])
            )
        );
    }

    #[test]
    fn length_cache_rejects_bad_input() {
        let tok = hex::encode([7u8; 32]);
        assert!(LengthCacheCore::new(tok.clone(), vec![]).validate().is_err());
        assert!(LengthCacheCore::new(tok.clone(), vec![("".into(), 1)]).validate().is_err());
        assert!(LengthCacheCore::new(
            tok.clone(),
            vec![("s0".into(), 1), ("s0".into(), 2)]
        )
        .validate()
        .is_err());
        assert!(LengthCacheCore::new("nothex".into(), vec![("s0".into(), 1)])
            .validate()
            .is_err());
    }

    #[test]
    fn collection_order_is_content() {
        let a = CollectionMember { role: "pretrain".into(), dataset: hex::encode([5u8; 32]) };
        let b = CollectionMember { role: "midtrain".into(), dataset: hex::encode([6u8; 32]) };
        let c1 = CollectionCore::new(vec![a.clone(), b.clone()]);
        let c2 = CollectionCore::new(vec![b, a]);
        assert_ne!(c1.collection_sha().unwrap(), c2.collection_sha().unwrap());
    }
}
