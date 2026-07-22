use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use chuk_datasets_core::CollectionCore;

use super::AppState;
use crate::auth::Scope;
use crate::error::ApiError;
use crate::store::{CollectionMemberRow, CollectionRow};

#[derive(Deserialize)]
pub struct CollectionRegister {
    pub core: CollectionCore,
    pub name: Option<String>,
    /// Optional client-claimed sha; mismatch with the recomputed one is a 400.
    pub collection_sha: Option<String>,
}

pub async fn register(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<CollectionRegister>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Write).await?;
    let (jcs, sha) = req.core.canonical()?;
    if let Some(claimed) = &req.collection_sha {
        if claimed != &sha {
            return Err(ApiError::BadRequest(format!(
                "collection_sha mismatch: claimed {claimed}, computed {sha} — refusing (P1)"
            )));
        }
    }
    // Members must be cataloged (§4.6: pinned, never floating).
    for m in &req.core.members {
        if !st.store.content_exists(&m.dataset).await? {
            return Err(ApiError::BadRequest(format!(
                "collection member {} is not cataloged",
                m.dataset
            )));
        }
    }
    let members: Vec<CollectionMemberRow> = req
        .core
        .members
        .iter()
        .enumerate()
        .map(|(i, m)| CollectionMemberRow {
            idx: i as i64,
            role: m.role.clone(),
            dataset_sha: m.dataset.clone(),
        })
        .collect();
    st.store
        .register_collection(
            &CollectionRow { collection_sha: sha.clone(), name: req.name, members_jcs: jcs },
            &members,
        )
        .await?;
    Ok(Json(json!({ "collection_sha": sha })))
}

pub async fn detail(
    State(st): State<AppState>,
    headers: HeaderMap,
    Path(sha): Path<String>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Read).await?;
    let row = st
        .store
        .collection(&sha)
        .await?
        .ok_or_else(|| ApiError::NotFound(format!("collection {sha}")))?;
    let core: Value = serde_json::from_str(&row.members_jcs)
        .map_err(|e| ApiError::Internal(anyhow::anyhow!("stored members unparseable: {e}")))?;
    let members: Vec<Value> = st
        .store
        .collection_members(&sha)
        .await?
        .into_iter()
        .map(|m| json!({ "idx": m.idx, "role": m.role, "dataset_sha": m.dataset_sha }))
        .collect();
    Ok(Json(json!({
        "collection_sha": sha, "name": row.name, "core": core, "members": members,
    })))
}
