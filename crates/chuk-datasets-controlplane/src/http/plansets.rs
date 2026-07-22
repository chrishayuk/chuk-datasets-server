//! PlanSets (§4.3): one catalog object, N resolvable member plan shas.
//! Registration validates the base params against the algorithm crate
//! (geometry + policy checks against the bound dataset's manifest) before
//! expanding — a planset can never mint plans the loader would refuse.

use axum::extract::{Path, State};
use axum::http::HeaderMap;
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use chuk_datasets_batchplan::{
    expand_seeds, ShuffleShardPack, TokenBudgetParams, ALGORITHM_ID as SHUFFLE_ID,
    TOKEN_BUDGET_ALGORITHM_ID,
};
use chuk_datasets_core::{ManifestCore, PlanParams};

use super::AppState;
use crate::auth::Scope;
use crate::error::ApiError;
use crate::store::{sortable_id, PlanRow, PlansetRow};

#[derive(Deserialize)]
pub struct PlansetRegister {
    pub name: String,
    pub base_params: PlanParams,
    pub seeds: Vec<u64>,
}

pub async fn register(
    State(st): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<PlansetRegister>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Write).await?;
    if req.seeds.is_empty() {
        return Err(ApiError::BadRequest("seeds must be non-empty".into()));
    }
    let content = st
        .store
        .content(&req.base_params.dataset)
        .await?
        .ok_or_else(|| {
            ApiError::BadRequest(format!(
                "planset references uncataloged dataset {}",
                req.base_params.dataset
            ))
        })?;

    // Validate the base plan with the algorithm that will serve it — a
    // planset can never mint plans a loader would refuse. Dispatch on the
    // algorithm id; unknown algorithms fail closed (§5 algorithm gate).
    match req.base_params.algorithm.as_str() {
        SHUFFLE_ID => {
            let manifest: ManifestCore =
                serde_json::from_str(&content.manifest_jcs).map_err(|e| {
                    ApiError::Internal(anyhow::anyhow!("stored manifest unparseable: {e}"))
                })?;
            ShuffleShardPack::from_params(&req.base_params, &manifest)
                .map_err(|e| ApiError::BadRequest(format!("base_params rejected: {e}")))?;
        }
        TOKEN_BUDGET_ALGORITHM_ID => {
            // When the dataset has a pinned length cache, validate the full
            // sampler construction (tokenizer join, skip filter leaves
            // samples); otherwise shape-validate the params.
            match st.store.lengths_for_content(&req.base_params.dataset).await? {
                Some(lengths_sha) => {
                    let row = st.store.content(&lengths_sha).await?.ok_or_else(|| {
                        ApiError::Internal(anyhow::anyhow!(
                            "dangling lengths_sha {lengths_sha}"
                        ))
                    })?;
                    let cache: chuk_datasets_core::LengthCacheCore =
                        serde_json::from_str(&row.manifest_jcs).map_err(|e| {
                            ApiError::Internal(anyhow::anyhow!(
                                "stored length cache unparseable: {e}"
                            ))
                        })?;
                    chuk_datasets_batchplan::TokenBudgetSampler::from_plan_and_cache(
                        &req.base_params,
                        &cache,
                    )
                    .map_err(|e| ApiError::BadRequest(format!("base_params rejected: {e}")))?;
                }
                None => {
                    TokenBudgetParams::from_plan(&req.base_params).map_err(|e| {
                        ApiError::BadRequest(format!("base_params rejected: {e}"))
                    })?;
                }
            }
        }
        other => {
            return Err(ApiError::BadRequest(format!(
                "unknown algorithm '{other}': only cataloged algorithm versions may serve plans"
            )));
        }
    }

    let members = expand_seeds(&req.base_params, &req.seeds)?;

    let planset = PlansetRow {
        id: sortable_id("PLS"),
        name: req.name.clone(),
        spec_json: json!({ "base_params": req.base_params, "seeds": req.seeds }).to_string(),
    };
    if !st.store.register_planset(&planset).await? {
        return Err(ApiError::Conflict(format!("planset '{}' already exists", req.name)));
    }
    let mut out = Vec::with_capacity(members.len());
    for (params, sha) in &members {
        let (jcs, _) = params.canonical()?;
        st.store
            .register_plan(&PlanRow {
                plan_sha: sha.clone(),
                params_jcs: jcs,
                dataset_sha: params.dataset.clone(),
                algorithm: params.algorithm.clone(),
                planset_id: Some(planset.id.clone()),
            })
            .await?;
        out.push(json!({ "seed": params.seed, "plan_sha": sha }));
    }
    Ok(Json(json!({ "id": planset.id, "name": planset.name, "members": out })))
}

pub async fn detail(
    State(st): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    st.auth(&headers, Scope::Read).await?;
    let row = st
        .store
        .planset(&id)
        .await?
        .ok_or_else(|| ApiError::NotFound(format!("planset {id}")))?;
    let spec: Value = serde_json::from_str(&row.spec_json)
        .map_err(|e| ApiError::Internal(anyhow::anyhow!("stored spec unparseable: {e}")))?;
    let plans = st.store.planset_plans(&id).await?;
    Ok(Json(json!({ "id": row.id, "name": row.name, "spec": spec, "plans": plans })))
}
