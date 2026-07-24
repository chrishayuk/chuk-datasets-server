//! chuk-datasets worker client (spec §6): `resolve → fetch → verify → cache
//! → refuse`. A crate the harness worker (`chuk-compute-worker`) links —
//! not a separate binary. The server is never in the data path; this client
//! talks to the control plane only for `resolve` and pulls bytes from the
//! resolved locations directly.
//!
//! - Local cache keyed by `content_sha`/shard sha, so repeat runs on the
//!   same lease hit disk, not R2. Verified on write AND on read.
//! - Refusal is structural: a sha mismatch (fetch or cache) is an error the
//!   caller cannot ignore; corrupt cache entries self-evict so a re-fetch
//!   can heal.
//! - `resolve` is callable at any time with the worker's credential — URL
//!   expiry mid-run re-resolves; a down server degrades to "cache only",
//!   never to unverified bytes.

pub mod cache;
pub mod error;
pub mod fetch;
pub mod resolve;

pub use cache::ContentCache;
pub use error::ClientError;
pub use fetch::{fetchable_location, shard_url, Fetcher};
pub use resolve::{Location, Manifest, ResolveClient, ResolvedContent, ResolvedPlan, Shard};
