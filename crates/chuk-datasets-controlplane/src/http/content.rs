use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use super::AppState;
use crate::auth::Scope;
use crate::error::ApiError;
use crate::store::{AddLocationOutcome, LocationRow, Store};

/// Shared assembly for content detail + resolve: manifest, envelope,
/// verification tier, locations.
pub async fn content_json(store: &dyn Store, sha: &str) -> Result<Value, ApiError> {
    let row = store
        .content(sha)
        .await?
        .ok_or_else(|| ApiError::NotFound(format!("content {sha}")))?;
    let manifest: Value = serde_json::from_str(&row.manifest_jcs)
        .map_err(|e| ApiError::Internal(anyhow::anyhow!("stored manifest unparseable: {e}")))?;
    let envelope: Value = serde_json::from_str(&row.envelope_json)
        .map_err(|e| ApiError::Internal(anyhow::anyhow!("stored envelope unparseable: {e}")))?;
    let locations: Vec<Value> = store
        .locations(sha)
        .await?
        .into_iter()
        .map(|l| json!({ "role": l.role, "backend": l.backend, "uri": l.uri, "status": l.status }))
        .collect();
    Ok(json!({
        "content_sha": sha, "schema": row.schema, "manifest": manifest,
        "envelope": envelope, "verification": row.verification, "locations": locations,
    }))
}

pub async fn detail(
    State(st): State<AppState>,
    headers: HeaderMap,
    Path(sha): Path<String>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Read).await?;
    content_json(&*st.store, &sha).await.map(Json)
}

#[derive(Deserialize)]
pub struct LocationAdd {
    pub role: String,
    pub backend: String,
    pub uri: String,
}

pub async fn add_location(
    State(st): State<AppState>,
    headers: HeaderMap,
    Path(sha): Path<String>,
    Json(req): Json<LocationAdd>,
) -> Result<Json<Value>, ApiError> {
    // Location changes are lifecycle-adjacent: admin, per the tiering (§6).
    st.auth(&headers, Scope::Admin).await?;
    if !st.store.content_exists(&sha).await? {
        return Err(ApiError::NotFound(format!("content {sha}")));
    }
    let loc = LocationRow {
        role: req.role,
        backend: req.backend,
        uri: req.uri,
        status: "live".to_string(),
    };
    match st.store.add_location(&sha, &loc).await? {
        AddLocationOutcome::Added => Ok(Json(json!({ "ok": true }))),
        AddLocationOutcome::CanonicalConflict => Err(ApiError::Conflict(
            "a live canonical location already exists for this content (§4.5: exactly one)".into(),
        )),
    }
}
