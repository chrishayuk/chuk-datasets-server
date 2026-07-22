//! Length caches (determinism doc / §4.2): the content-addressed
//! sample-order + lengths artifact the token-budget algorithm consumes.
//! Registered as a content row under schema `chuk-length-cache-1`; dataset
//! versions pin one via `lengths_sha`.

use axum::extract::State;
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use chuk_datasets_core::LengthCacheCore;

use super::AppState;
use crate::auth::Scope;
use crate::error::ApiError;
use crate::store::ContentRow;

#[derive(Deserialize)]
pub struct LengthCacheRegister {
    pub core: LengthCacheCore,
    /// Optional client-claimed sha; mismatch with the recomputed one is a 400.
    pub lengths_sha: Option<String>,
}

pub async fn register(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<LengthCacheRegister>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Write).await?;
    let (jcs, sha) = req.core.canonical()?;
    if let Some(claimed) = &req.lengths_sha {
        if claimed != &sha {
            return Err(ApiError::BadRequest(format!(
                "lengths_sha mismatch: claimed {claimed}, computed {sha} — refusing (P1)"
            )));
        }
    }
    st.store
        .upsert_content(&ContentRow {
            content_sha: sha.clone(),
            schema: chuk_datasets_core::LENGTH_CACHE_SCHEMA.to_string(),
            manifest_jcs: jcs,
            envelope_json: json!({ "n_samples": req.core.samples.len() }).to_string(),
            // Deterministically derived + server-recomputed sha; the §5
            // derived-artifact tiers apply to *dumped* bytes, not to a form
            // the server just canonicalized itself.
            verification: "verified-sampled".to_string(),
        })
        .await?;
    Ok(Json(json!({ "lengths_sha": sha, "n_samples": req.core.samples.len() })))
}
