//! chuk-datasets control plane library (spec: docs/chuk-datasets-spec.md).
//!
//! Layering: `store/` (adapter seam: sqlite local, postgres/Neon prod) ←
//! `http/` (axum handlers, one file per resource) with `auth` (scoped bearer
//! keys) and `chuk-datasets-core` (frozen identity forms) underneath.

pub mod auth;
pub mod config;
pub mod error;
pub mod http;
pub mod store;
