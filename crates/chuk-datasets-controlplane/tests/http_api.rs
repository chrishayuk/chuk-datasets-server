//! End-to-end HTTP tests against the router with an in-memory SQLite store:
//! the v11 TinyStories worked example (spec §4.4) exercised over the wire —
//! register dataset → version → plan → collection → resolve — plus the
//! refusal paths (sha mismatch, immutability, canonical conflict, auth).

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::util::ServiceExt;

use chuk_datasets_controlplane::http::{self, AppState};
use chuk_datasets_controlplane::store;
use chuk_datasets_core::{
    CollectionCore, CollectionMember, ManifestCore, PlanParams, ShardEntry,
    PLAN_PARAMS_SCHEMA,
};

const ADMIN: &str = "test-admin-token";

async fn app() -> Router {
    let store = store::open("sqlite::memory:").await.unwrap();
    http::router(AppState { store, bootstrap_admin_token: Some(ADMIN.to_string()) })
}

async fn call(app: &Router, method: &str, path: &str, body: Option<Value>) -> (StatusCode, Value) {
    let mut req = Request::builder()
        .method(method)
        .uri(path)
        .header("authorization", format!("Bearer {ADMIN}"));
    if body.is_some() {
        req = req.header("content-type", "application/json");
    }
    let req = req
        .body(body.map(|b| Body::from(b.to_string())).unwrap_or_else(Body::empty))
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    };
    (status, value)
}

fn manifest() -> ManifestCore {
    ManifestCore::new(vec![ShardEntry {
        sha256: hex::encode([7u8; 32]),
        size: "1048576".into(),
        offset: "0".into(),
    }])
}

#[tokio::test]
async fn healthz() {
    let app = app().await;
    let (status, body) = call(&app, "GET", "/healthz", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], json!(true));
}

#[tokio::test]
async fn tinystories_worked_example_end_to_end() {
    let app = app().await;

    // Dataset.
    let (status, _) = call(
        &app,
        "POST",
        "/v1/datasets",
        Some(json!({ "name": "tinystories", "class": "pretrain-stream", "description": "ref" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Duplicate name → 409.
    let (status, _) = call(
        &app,
        "POST",
        "/v1/datasets",
        Some(json!({ "name": "tinystories", "class": "pretrain-stream" })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);

    // Version with a correct claimed sha (A0 posture: claim + server recompute).
    let m = manifest();
    let content_sha = m.content_sha().unwrap();
    let (status, body) = call(
        &app,
        "POST",
        "/v1/datasets/tinystories/versions",
        Some(json!({
            "version_id": "v11",
            "manifest_core": m,
            "content_sha": content_sha,
            "provenance": {
                "source": "hf", "repo": "roneneldan/TinyStories",
                "revision": "abc123", "datasets_version": "2.19.0"
            },
            "verification": "verified-2run"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["content_sha"], json!(content_sha));

    // Same version_id again → 409 (immutable).
    let (status, _) = call(
        &app,
        "POST",
        "/v1/datasets/tinystories/versions",
        Some(json!({ "version_id": "v11", "manifest_core": manifest(), "provenance": {} })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);

    // Wrong claimed sha → 400 refusal.
    let (status, body) = call(
        &app,
        "POST",
        "/v1/datasets/tinystories/versions",
        Some(json!({
            "version_id": "v12", "manifest_core": manifest(),
            "content_sha": hex::encode([0u8; 32]), "provenance": {}
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].as_str().unwrap().contains("mismatch"));

    // Locations: canonical once, second canonical refused.
    let (status, _) = call(
        &app,
        "POST",
        &format!("/v1/content/{content_sha}/locations"),
        Some(json!({ "role": "canonical", "backend": "r2", "uri": "s3://chuk-datasets/ts" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(
        &app,
        "POST",
        &format!("/v1/content/{content_sha}/locations"),
        Some(json!({ "role": "canonical", "backend": "r2", "uri": "s3://other/ts" })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);

    // Plan for the PE-0 sweep.
    let params = PlanParams {
        schema: PLAN_PARAMS_SCHEMA.into(),
        dataset: content_sha.clone(),
        tokenizer: hex::encode([8u8; 32]),
        algorithm: "shuffle-shard-pack@1.0.0".into(),
        seed: "0".into(),
        params: json!({ "seq_len": 512, "batch_size": 64, "packing": "none" }),
    };
    let plan_sha = params.plan_sha().unwrap();
    let (status, body) = call(&app, "POST", "/v1/plans", Some(json!({ "params": params }))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["plan_sha"], json!(plan_sha));

    // Plan referencing uncataloged content → 400.
    let mut orphan = params.clone();
    orphan.dataset = hex::encode([9u8; 32]);
    let (status, _) = call(&app, "POST", "/v1/plans", Some(json!({ "params": orphan }))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Collection over the cataloged member.
    let core = CollectionCore::new(vec![CollectionMember {
        role: "pretrain".into(),
        dataset: content_sha.clone(),
    }]);
    let coll_sha = core.collection_sha().unwrap();
    let (status, body) = call(
        &app,
        "POST",
        "/v1/collections",
        Some(json!({ "core": core, "name": "v12-training-data" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["collection_sha"], json!(coll_sha));
    let (status, body) = call(&app, "GET", &format!("/v1/collections/{coll_sha}"), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["members"][0]["dataset_sha"], json!(content_sha));

    // Resolve: name@sha + plan → manifest + locations + plan params.
    let (status, body) = call(
        &app,
        "GET",
        &format!("/v1/resolve?dataset=tinystories@{content_sha}&plan={plan_sha}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["verification"], json!("verified-2run"));
    assert_eq!(body["locations"][0]["uri"], json!("s3://chuk-datasets/ts"));
    assert_eq!(body["plan"]["plan_sha"], json!(plan_sha));
    assert_eq!(body["manifest"]["schema"], json!("chuk-manifest-core-1"));

    // Resolve with a floating ref (no sha) → 400.
    let (status, _) = call(&app, "GET", "/v1/resolve?dataset=tinystories", None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Resolve with a plan bound to a different dataset → 400.
    let other = ManifestCore::new(vec![ShardEntry {
        sha256: hex::encode([10u8; 32]),
        size: "1".into(),
        offset: "0".into(),
    }]);
    let other_sha = other.content_sha().unwrap();
    let (status, _) = call(
        &app,
        "POST",
        "/v1/datasets/tinystories/versions",
        Some(json!({ "version_id": "v11-alt", "manifest_core": other, "provenance": {} })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = call(
        &app,
        "GET",
        &format!("/v1/resolve?dataset={other_sha}&plan={plan_sha}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].as_str().unwrap().contains("binds dataset"));

    // Dataset detail lists both versions.
    let (status, body) = call(&app, "GET", "/v1/datasets/tinystories", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["versions"].as_array().unwrap().len(), 2);

    // Unknown resources → 404.
    for path in [
        format!("/v1/content/{}", hex::encode([0u8; 32])),
        format!("/v1/plans/{}", hex::encode([0u8; 32])),
        format!("/v1/collections/{}", hex::encode([0u8; 32])),
        "/v1/datasets/missing".to_string(),
    ] {
        let (status, _) = call(&app, "GET", &path, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
    }
}

#[tokio::test]
async fn pe0_planset_flow() {
    let app = app().await;
    // Catalog a dataset version big enough for the geometry: 1 MiB of u32
    // tokens = 262144 tokens; seq_len 512 → 512 sequences; batch 64 → 8/epoch.
    let (status, _) = call(
        &app,
        "POST",
        "/v1/datasets",
        Some(json!({ "name": "tinystories", "class": "pretrain-stream" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let m = manifest();
    let content_sha = m.content_sha().unwrap();
    let (status, _) = call(
        &app,
        "POST",
        "/v1/datasets/tinystories/versions",
        Some(json!({ "version_id": "tok-v1", "manifest_core": m, "provenance": {} })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let base = PlanParams {
        schema: PLAN_PARAMS_SCHEMA.into(),
        dataset: content_sha.clone(),
        tokenizer: hex::encode([8u8; 32]),
        algorithm: "shuffle-shard-pack@1.0.0".into(),
        seed: "0".into(),
        params: json!({ "seq_len": 512, "batch_size": 64, "packing": "none" }),
    };

    // PE-0 shape: one object, three seeds, three resolvable plan shas.
    let (status, body) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({ "name": "pe0", "base_params": base, "seeds": [0, 1, 2] })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let members = body["members"].as_array().unwrap();
    assert_eq!(members.len(), 3);
    let shas: std::collections::HashSet<&str> =
        members.iter().map(|m| m["plan_sha"].as_str().unwrap()).collect();
    assert_eq!(shas.len(), 3);
    let planset_id = body["id"].as_str().unwrap().to_string();

    // Members resolve like any plan.
    let member_sha = members[0]["plan_sha"].as_str().unwrap();
    let (status, body) = call(
        &app,
        "GET",
        &format!("/v1/resolve?dataset={content_sha}&plan={member_sha}"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["plan"]["params"]["seed"], json!("0"));

    // Detail lists all member plans.
    let (status, body) = call(&app, "GET", &format!("/v1/plansets/{planset_id}"), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["plans"].as_array().unwrap().len(), 3);

    // Duplicate name → 409.
    let base2: PlanParams = serde_json::from_value(json!({
        "schema": PLAN_PARAMS_SCHEMA, "dataset": content_sha,
        "tokenizer": hex::encode([8u8; 32]),
        "algorithm": "shuffle-shard-pack@1.0.0", "seed": "0",
        "params": { "seq_len": 512, "batch_size": 64, "packing": "none" }
    }))
    .unwrap();
    let (status, _) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({ "name": "pe0", "base_params": base2, "seeds": [0] })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);

    // Base the algorithm refuses (greedy-pack in v1) → 400 at registration,
    // not at load time on a worker.
    let greedy = json!({
        "schema": PLAN_PARAMS_SCHEMA, "dataset": content_sha,
        "tokenizer": hex::encode([8u8; 32]),
        "algorithm": "shuffle-shard-pack@1.0.0", "seed": "0",
        "params": { "seq_len": 512, "batch_size": 64, "packing": "greedy-pack" }
    });
    let (status, body) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({ "name": "pe0-greedy", "base_params": greedy, "seeds": [0] })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].as_str().unwrap().contains("rejected"));

    // Empty seeds → 400.
    let (status, _) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({ "name": "pe0-empty", "base_params": json!({
            "schema": PLAN_PARAMS_SCHEMA, "dataset": content_sha,
            "tokenizer": hex::encode([8u8; 32]),
            "algorithm": "shuffle-shard-pack@1.0.0", "seed": "0",
            "params": { "seq_len": 512, "batch_size": 64, "packing": "none" }
        }), "seeds": [] })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn length_cache_flow() {
    let app = app().await;
    let (status, _) = call(
        &app,
        "POST",
        "/v1/datasets",
        Some(json!({ "name": "tinystories", "class": "pretrain-stream" })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let tok = hex::encode([8u8; 32]);
    let core = json!({
        "schema": "chuk-length-cache-1",
        "tokenizer": tok,
        "samples": (0..30).map(|i| json!([format!("s{i:03}"), i % 200 + 10])).collect::<Vec<_>>(),
    });

    // Register the cache; wrong claimed sha refuses.
    let (status, body) = call(
        &app,
        "POST",
        "/v1/length-caches",
        Some(json!({ "core": core, "lengths_sha": hex::encode([0u8; 32]) })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, body) = call(&app, "POST", "/v1/length-caches", Some(json!({ "core": core }))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let lengths_sha = body["lengths_sha"].as_str().unwrap().to_string();

    // Version referencing a bogus lengths_sha refuses; the real one lands.
    let m = manifest();
    let content_sha = m.content_sha().unwrap();
    let (status, _) = call(
        &app,
        "POST",
        "/v1/datasets/tinystories/versions",
        Some(json!({
            "version_id": "tok-v1", "manifest_core": m, "provenance": {},
            "lengths_sha": hex::encode([1u8; 32])
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, body) = call(
        &app,
        "POST",
        "/v1/datasets/tinystories/versions",
        Some(json!({
            "version_id": "tok-v1", "manifest_core": manifest(), "provenance": {},
            "tokenizer_sha": tok, "lengths_sha": lengths_sha
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    // Token-budget planset now validates against the REAL cache: a tokenizer
    // mismatch in base_params is caught at registration time.
    let base = |tokenizer: String| {
        json!({
            "schema": PLAN_PARAMS_SCHEMA, "dataset": content_sha,
            "tokenizer": tokenizer, "algorithm": "chuk-mlx-token-budget@1.0.0",
            "seed": "0", "params": { "token_budget": 512 }
        })
    };
    let (status, body) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({ "name": "tb-bad", "base_params": base(hex::encode([9u8; 32])), "seeds": [0] })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["error"].as_str().unwrap().contains("tokenizer mismatch"));
    let (status, body) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({ "name": "tb", "base_params": base(tok.clone()), "seeds": [0, 1, 2] })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["members"].as_array().unwrap().len(), 3);

    // Unknown algorithm fails closed.
    let mut alien = base(tok);
    alien["algorithm"] = json!("mystery-batcher@0.1.0");
    let (status, body) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({ "name": "alien", "base_params": alien, "seeds": [0] })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].as_str().unwrap().contains("unknown algorithm"));

    // Resolve surfaces the pinned cache sha for workers.
    let (status, body) = call(&app, "GET", &format!("/v1/resolve?dataset={content_sha}"), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["lengths_sha"].as_str().unwrap(), lengths_sha);
    // And the cache itself is fetchable content.
    let (status, body) = call(&app, "GET", &format!("/v1/content/{lengths_sha}"), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["schema"], json!("chuk-length-cache-1"));
}

#[tokio::test]
async fn plan_and_collection_refusal_paths() {
    let app = app().await;
    call(
        &app,
        "POST",
        "/v1/datasets",
        Some(json!({ "name": "d", "class": "eval-set" })),
    )
    .await;
    let m = manifest();
    let content_sha = m.content_sha().unwrap();
    call(
        &app,
        "POST",
        "/v1/datasets/d/versions",
        Some(json!({ "version_id": "v1", "manifest_core": m, "provenance": {} })),
    )
    .await;

    let params = PlanParams {
        schema: PLAN_PARAMS_SCHEMA.into(),
        dataset: content_sha.clone(),
        tokenizer: hex::encode([8u8; 32]),
        algorithm: "chuk-mlx-token-budget@1.0.0".into(),
        seed: "0".into(),
        params: json!({ "token_budget": 512 }),
    };
    let plan_sha = params.plan_sha().unwrap();

    // Plan register: correct claimed sha OK; wrong claimed sha 400.
    let (status, _) = call(
        &app,
        "POST",
        "/v1/plans",
        Some(json!({ "params": params, "plan_sha": plan_sha })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = call(
        &app,
        "POST",
        "/v1/plans",
        Some(json!({ "params": params, "plan_sha": hex::encode([0u8; 32]) })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].as_str().unwrap().contains("mismatch"));

    // Plan detail round-trips the stored canonical params.
    let (status, body) = call(&app, "GET", &format!("/v1/plans/{plan_sha}"), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["params"]["seed"], json!("0"));
    assert_eq!(body["algorithm"], json!("chuk-mlx-token-budget@1.0.0"));

    // Collections: claimed-sha match and mismatch; uncataloged member.
    let core = CollectionCore::new(vec![CollectionMember {
        role: "eval".into(),
        dataset: content_sha.clone(),
    }]);
    let coll_sha = core.collection_sha().unwrap();
    let (status, _) = call(
        &app,
        "POST",
        "/v1/collections",
        Some(json!({ "core": core, "collection_sha": coll_sha })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = call(
        &app,
        "POST",
        "/v1/collections",
        Some(json!({ "core": core, "collection_sha": hex::encode([0u8; 32]) })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let orphan_core = CollectionCore::new(vec![CollectionMember {
        role: "eval".into(),
        dataset: hex::encode([3u8; 32]),
    }]);
    let (status, body) = call(&app, "POST", "/v1/collections", Some(json!({ "core": orphan_core }))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].as_str().unwrap().contains("not cataloged"));

    // Plansets: uncataloged dataset 400; detail 404.
    let mut orphan_base = params.clone();
    orphan_base.dataset = hex::encode([4u8; 32]);
    let (status, body) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({ "name": "orphan", "base_params": orphan_base, "seeds": [0] })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].as_str().unwrap().contains("uncataloged"));
    let (status, _) = call(&app, "GET", "/v1/plansets/PLS-nope", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Token-budget planset without a length cache: shape-validated only.
    let (status, body) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({ "name": "no-cache", "base_params": params, "seeds": [0, 1] })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["members"].as_array().unwrap().len(), 2);
    let (status, body) = call(
        &app,
        "GET",
        &format!("/v1/plansets/{}", body["id"].as_str().unwrap()),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["spec"]["seeds"], json!([0, 1]));
}

#[tokio::test]
async fn corrupt_store_rows_surface_as_500_not_silent() {
    // Rows a well-behaved server never writes (the registration path
    // recomputes every JCS) must still fail loudly if they appear: planset
    // validation reads stored frozen forms and a parse failure is a 500,
    // never a silently-skipped check.
    use chuk_datasets_controlplane::store::{self as st_mod, ContentRow, DatasetRow, VersionRow};
    let st = st_mod::open("sqlite::memory:").await.unwrap();
    let bad_manifest_sha = hex::encode([1u8; 32]);
    let bad_cache_sha = hex::encode([2u8; 32]);
    let ds_sha = hex::encode([3u8; 32]);
    for (sha, schema, jcs) in [
        (&bad_manifest_sha, "chuk-manifest-core-1", "not json {"),
        (&ds_sha, "chuk-manifest-core-1", r#"{"schema":"chuk-manifest-core-1","shards":[]}"#),
        (&bad_cache_sha, "chuk-length-cache-1", "not json {"),
    ] {
        st.upsert_content(&ContentRow {
            content_sha: sha.clone(),
            schema: schema.into(),
            manifest_jcs: jcs.into(),
            envelope_json: "{}".into(),
            verification: "single-dump".into(),
        })
        .await
        .unwrap();
    }
    let ds = DatasetRow {
        id: "DS-1".into(),
        name: "d".into(),
        class: "eval-set".into(),
        description: String::new(),
    };
    st.create_dataset(&ds).await.unwrap();
    st.register_version(
        &VersionRow {
            id: "DSV-1".into(),
            version_id: "v1".into(),
            content_sha: ds_sha.clone(),
            provenance_json: "{}".into(),
            derived_from: None,
            tokenizer_sha: None,
            lengths_sha: Some(bad_cache_sha),
        },
        &ds.id,
    )
    .await
    .unwrap();
    let app = http::router(AppState { store: st, bootstrap_admin_token: Some(ADMIN.into()) });

    // Shuffle planset against garbage manifest bytes → 500.
    let base = |dataset: &str, algorithm: &str, params: Value| {
        json!({
            "schema": PLAN_PARAMS_SCHEMA, "dataset": dataset,
            "tokenizer": hex::encode([8u8; 32]),
            "algorithm": algorithm, "seed": "0", "params": params
        })
    };
    let (status, _) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({
            "name": "a",
            "base_params": base(&bad_manifest_sha, "shuffle-shard-pack@1.0.0",
                json!({ "seq_len": 8, "batch_size": 2, "packing": "none" })),
            "seeds": [0]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);

    // Token-budget planset whose version pins garbage cache bytes → 500.
    let (status, _) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({
            "name": "b",
            "base_params": base(&ds_sha, "chuk-mlx-token-budget@1.0.0", json!({})),
            "seeds": [0]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);

    // No-cache shape validation still rejects bad params with a 400.
    let (status, body) = call(
        &app,
        "POST",
        "/v1/plansets",
        Some(json!({
            "name": "c",
            "base_params": base(&bad_manifest_sha, "chuk-mlx-token-budget@1.0.0",
                json!({ "token_budget": 0 })),
            "seeds": [0]
        })),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["error"].as_str().unwrap().contains("rejected"));
}

#[tokio::test]
async fn writes_require_auth() {
    let app = app().await;
    // No token: read is open (no keys exist), write is not.
    let req = Request::builder().uri("/v1/datasets").body(Body::empty()).unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/datasets")
        .header("content-type", "application/json")
        .body(Body::from(json!({ "name": "x", "class": "eval-set" }).to_string()))
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn rejects_bad_dataset_names() {
    let app = app().await;
    for name in ["", "/leading", "trailing/"] {
        let (status, _) = call(
            &app,
            "POST",
            "/v1/datasets",
            Some(json!({ "name": name, "class": "eval-set" })),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "name {name:?}");
    }
}
