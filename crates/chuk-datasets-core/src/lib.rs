//! chuk-datasets identity core.
//!
//! Implements spec §4.0–§4.6 (docs/chuk-datasets-spec.md): RFC 8785
//! canonicalization under the house rules, the frozen hashed forms
//! (manifest core, plan params, collection), and the normative batch-order
//! fingerprint. This crate is linked by the control plane, the worker
//! client, and the batching algorithms — one implementation of identity.

pub mod fingerprint;
pub mod identity;
pub mod jcs;

pub use fingerprint::{batch_order_fingerprint, DEFAULT_FINGERPRINT_BATCHES};
pub use identity::{
    is_canonical_decimal, is_sha256_hex, sha256_hex, CollectionCore, CollectionMember,
    IdentityError, LengthCacheCore, ManifestCore, PlanParams, ShardEntry, COLLECTION_SCHEMA,
    LENGTH_CACHE_SCHEMA, MANIFEST_CORE_SCHEMA, PLAN_PARAMS_SCHEMA,
};
pub use jcs::{to_jcs, CanonError, MAX_SAFE_INT};
