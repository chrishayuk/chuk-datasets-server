use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use chuk_datasets_core::ManifestCore;

use super::AppState;
use crate::auth::Scope;
use crate::error::ApiError;
use crate::store::{sortable_id, ContentRow, DatasetRow, VersionRow};

#[derive(Deserialize)]
pub struct DatasetCreate {
    pub name: String,
    pub class: String,
    #[serde(default)]
    pub description: String,
}

pub async fn create(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<DatasetCreate>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Write).await?;
    if req.name.is_empty() || req.name.starts_with('/') || req.name.ends_with('/') {
        return Err(ApiError::BadRequest(
            "name must be a bare path like 'tinystories' or 'cn7/band-shards'".into(),
        ));
    }
    let row = DatasetRow {
        id: sortable_id("DS"),
        name: req.name.clone(),
        class: req.class,
        description: req.description,
    };
    if !st.store.create_dataset(&row).await? {
        return Err(ApiError::Conflict(format!("dataset '{}' already exists", req.name)));
    }
    Ok(Json(json!({ "id": row.id, "name": row.name })))
}

pub async fn list(
    State(st): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Read).await?;
    let items: Vec<Value> = st
        .store
        .list_datasets()
        .await?
        .into_iter()
        .map(|d| json!({ "id": d.id, "name": d.name, "class": d.class, "description": d.description }))
        .collect();
    Ok(Json(json!({ "datasets": items })))
}

pub async fn detail(
    State(st): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Read).await?;
    let ds = st
        .store
        .dataset_by_name(&name)
        .await?
        .ok_or_else(|| ApiError::NotFound(format!("dataset '{name}'")))?;
    let versions: Vec<Value> = st
        .store
        .versions_of(&ds.id)
        .await?
        .into_iter()
        .map(|v| {
            json!({
                "id": v.id, "version_id": v.version_id, "content_sha": v.content_sha,
                "derived_from": v.derived_from, "tokenizer_sha": v.tokenizer_sha,
                "lengths_sha": v.lengths_sha,
            })
        })
        .collect();
    Ok(Json(json!({
        "id": ds.id, "name": ds.name, "class": ds.class, "description": ds.description,
        "versions": versions,
    })))
}

#[derive(Deserialize)]
pub struct VersionRegister {
    pub version_id: String,
    pub manifest_core: ManifestCore,
    pub provenance: Value,
    #[serde(default)]
    pub envelope: Value,
    /// Optional client-claimed sha; mismatch with the recomputed one is a 400.
    pub content_sha: Option<String>,
    pub derived_from: Option<String>,
    pub tokenizer_sha: Option<String>,
    /// sha of a registered `chuk-length-cache-1` content row (see
    /// /v1/length-caches); pins the version's sample order + lengths.
    pub lengths_sha: Option<String>,
    pub verification: Option<String>,
}

pub async fn register_version(
    State(st): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
    Json(req): Json<VersionRegister>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Write).await?;
    let (jcs, sha) = req.manifest_core.canonical()?;
    if let Some(claimed) = &req.content_sha {
        if claimed != &sha {
            return Err(ApiError::BadRequest(format!(
                "content_sha mismatch: claimed {claimed}, computed {sha} — refusing (P1)"
            )));
        }
    }
    let ds = st
        .store
        .dataset_by_name(&name)
        .await?
        .ok_or_else(|| ApiError::NotFound(format!("dataset '{name}'")))?;

    // A referenced length cache must exist and be the right frozen form.
    if let Some(lengths_sha) = &req.lengths_sha {
        let row = st.store.content(lengths_sha).await?.ok_or_else(|| {
            ApiError::BadRequest(format!("lengths_sha {lengths_sha} is not cataloged"))
        })?;
        if row.schema != chuk_datasets_core::LENGTH_CACHE_SCHEMA {
            return Err(ApiError::BadRequest(format!(
                "lengths_sha {lengths_sha} has schema {}, not {}",
                row.schema,
                chuk_datasets_core::LENGTH_CACHE_SCHEMA
            )));
        }
    }

    let envelope = if req.envelope.is_null() { json!({}) } else { req.envelope };
    st.store
        .upsert_content(&ContentRow {
            content_sha: sha.clone(),
            schema: chuk_datasets_core::MANIFEST_CORE_SCHEMA.to_string(),
            manifest_jcs: jcs,
            envelope_json: envelope.to_string(),
            verification: req.verification.unwrap_or_else(|| "single-dump".to_string()),
        })
        .await?;

    let row = VersionRow {
        id: sortable_id("DSV"),
        version_id: req.version_id.clone(),
        content_sha: sha.clone(),
        provenance_json: req.provenance.to_string(),
        derived_from: req.derived_from,
        tokenizer_sha: req.tokenizer_sha,
        lengths_sha: req.lengths_sha,
    };
    if !st.store.register_version(&row, &ds.id).await? {
        return Err(ApiError::Conflict(format!(
            "version '{}' already exists on dataset '{name}' (versions are immutable)",
            req.version_id
        )));
    }
    Ok(Json(json!({ "id": row.id, "content_sha": sha })))
}
