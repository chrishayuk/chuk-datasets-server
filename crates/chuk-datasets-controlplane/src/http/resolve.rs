//! Resolve (§6): the worker-facing call. Fetch-URL signing lands with the
//! R2 backend + grant integration (PIN-6); until then it returns manifest,
//! verification tier, and raw location URIs.

use axum::extract::{Query, State};
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use super::content::content_json;
use super::AppState;
use crate::auth::Scope;
use crate::error::ApiError;

#[derive(Deserialize)]
pub struct ResolveQuery {
    /// `<dataset-name>@<content_sha>` or a bare content_sha.
    pub dataset: String,
    pub plan: Option<String>,
}

pub async fn resolve(
    State(st): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ResolveQuery>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Read).await?;
    let sha = match q.dataset.rsplit_once('@') {
        Some((_name, sha)) => sha.to_string(),
        None => q.dataset.clone(),
    };
    if !chuk_datasets_core::is_sha256_hex(&sha) {
        return Err(ApiError::BadRequest(
            "dataset ref must end in a content_sha: '<name>@<sha>' or bare sha \
             (workers receive concrete shas only)"
                .into(),
        ));
    }
    let mut body = content_json(&*st.store, &sha).await?;
    // Surface the pinned length cache so workers can fetch it by sha
    // (the token-budget plan input).
    if let Some(lengths_sha) = st.store.lengths_for_content(&sha).await? {
        body["lengths_sha"] = json!(lengths_sha);
    }
    if let Some(plan_sha) = &q.plan {
        let plan = st
            .store
            .plan(plan_sha)
            .await?
            .ok_or_else(|| ApiError::NotFound(format!("plan {plan_sha}")))?;
        if plan.dataset_sha != sha {
            return Err(ApiError::BadRequest(format!(
                "plan {plan_sha} binds dataset {}, not {sha} — refusing (P1)",
                plan.dataset_sha
            )));
        }
        let params: Value = serde_json::from_str(&plan.params_jcs)
            .map_err(|e| ApiError::Internal(anyhow::anyhow!("stored params unparseable: {e}")))?;
        body["plan"] = json!({ "plan_sha": plan_sha, "params": params });
    }
    Ok(Json(body))
}
