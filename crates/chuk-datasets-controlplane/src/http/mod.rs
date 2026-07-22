//! HTTP API (spec §6), one file per resource. Handlers are thin: auth check,
//! identity recompute (server-side, refuse on mismatch — P1), store call.
//!
//! Lifecycle jobs (publish/demote/restore) and retire are NOT here yet:
//! retire stays structurally absent until the experiments server's
//! live-reference query ships (spec §7.2).

pub mod collections;
pub mod content;
pub mod datasets;
pub mod length_caches;
pub mod plans;
pub mod plansets;
pub mod resolve;

use std::sync::Arc;

use axum::http::HeaderMap;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::auth::{require_scope, Scope};
use crate::error::ApiError;
use crate::store::Store;

#[derive(Clone)]
pub struct AppState {
    pub store: Arc<dyn Store>,
    pub bootstrap_admin_token: Option<String>,
}

impl AppState {
    pub async fn auth(&self, headers: &HeaderMap, scope: Scope) -> Result<(), ApiError> {
        require_scope(&*self.store, self.bootstrap_admin_token.as_deref(), headers, scope).await
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/datasets", get(datasets::list).post(datasets::create))
        .route("/v1/datasets/{name}", get(datasets::detail))
        .route("/v1/datasets/{name}/versions", post(datasets::register_version))
        .route("/v1/content/{sha}", get(content::detail))
        .route("/v1/length-caches", post(length_caches::register))
        .route("/v1/content/{sha}/locations", post(content::add_location))
        .route("/v1/plans", post(plans::register))
        .route("/v1/plans/{sha}", get(plans::detail))
        .route("/v1/plansets", post(plansets::register))
        .route("/v1/plansets/{id}", get(plansets::detail))
        .route("/v1/collections", post(collections::register))
        .route("/v1/collections/{sha}", get(collections::detail))
        .route("/v1/resolve", get(resolve::resolve))
        .with_state(state)
}

async fn healthz() -> Json<Value> {
    Json(json!({ "ok": true }))
}
