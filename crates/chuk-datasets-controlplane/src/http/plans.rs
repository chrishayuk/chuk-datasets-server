use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use chuk_datasets_core::PlanParams;

use super::AppState;
use crate::auth::Scope;
use crate::error::ApiError;
use crate::store::PlanRow;

#[derive(Deserialize)]
pub struct PlanRegister {
    pub params: PlanParams,
    /// Optional client-claimed sha; mismatch with the recomputed one is a 400.
    pub plan_sha: Option<String>,
    pub planset_id: Option<String>,
}

pub async fn register(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<PlanRegister>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Write).await?;
    let (jcs, sha) = req.params.canonical()?;
    if let Some(claimed) = &req.plan_sha {
        if claimed != &sha {
            return Err(ApiError::BadRequest(format!(
                "plan_sha mismatch: claimed {claimed}, computed {sha} — refusing (P1)"
            )));
        }
    }
    if !st.store.content_exists(&req.params.dataset).await? {
        return Err(ApiError::BadRequest(format!(
            "plan references uncataloged dataset {}",
            req.params.dataset
        )));
    }
    st.store
        .register_plan(&PlanRow {
            plan_sha: sha.clone(),
            params_jcs: jcs,
            dataset_sha: req.params.dataset.clone(),
            algorithm: req.params.algorithm.clone(),
            planset_id: req.planset_id,
        })
        .await?;
    Ok(Json(json!({ "plan_sha": sha })))
}

pub async fn detail(
    State(st): State<AppState>,
    headers: HeaderMap,
    Path(sha): Path<String>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Read).await?;
    let plan = st
        .store
        .plan(&sha)
        .await?
        .ok_or_else(|| ApiError::NotFound(format!("plan {sha}")))?;
    let params: Value = serde_json::from_str(&plan.params_jcs)
        .map_err(|e| ApiError::Internal(anyhow::anyhow!("stored params unparseable: {e}")))?;
    Ok(Json(json!({
        "plan_sha": sha, "params": params, "dataset_sha": plan.dataset_sha,
        "algorithm": plan.algorithm, "planset_id": plan.planset_id,
    })))
}
