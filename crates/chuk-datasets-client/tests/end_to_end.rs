//! End-to-end worker-path test — the data side of gate G1 in miniature:
//! a real control plane (sqlite store) and a real byte server run
//! in-process; the client resolves a dataset+plan, fetches shards from the
//! resolved location, verifies, caches, and refuses tampered bytes.

use std::sync::Arc;

use axum::routing::get;
use axum::Router;

use chuk_datasets_client::{ContentCache, Fetcher, ResolveClient};
use chuk_datasets_controlplane::http::{self, AppState};
use chuk_datasets_controlplane::store::{
    self, ContentRow, DatasetRow, LocationRow, PlanRow, VersionRow,
};
use chuk_datasets_core::{
    sha256_hex, LengthCacheCore, ManifestCore, PlanParams, ShardEntry, PLAN_PARAMS_SCHEMA,
};

struct TestRig {
    base_url: String,
    shard_bytes: Vec<u8>,
    shard_sha: String,
    content_sha: String,
    plan_sha: String,
    lengths_sha: String,
}

/// Boot control plane + byte server on ephemeral ports; seed one dataset
/// version (with length cache), one canonical http location, one plan.
async fn rig(tamper: bool) -> TestRig {
    let st = store::open("sqlite::memory:").await.unwrap();

    let shard_bytes: Vec<u8> = (0u32..256).flat_map(|t| t.to_le_bytes()).collect();
    let shard_sha = sha256_hex(&shard_bytes);
    let manifest = ManifestCore::new(vec![ShardEntry {
        sha256: shard_sha.clone(),
        size: shard_bytes.len().to_string(),
        offset: "0".into(),
    }]);
    let (manifest_jcs, content_sha) = manifest.canonical().unwrap();

    let tokenizer = hex::encode([5u8; 32]);
    let cache_core = LengthCacheCore::new(
        tokenizer.clone(),
        (0..40).map(|i| (format!("s{i:03}"), (i % 200 + 10) as u64)).collect(),
    );
    let (cache_jcs, lengths_sha) = cache_core.canonical().unwrap();

    let plan = PlanParams {
        schema: PLAN_PARAMS_SCHEMA.into(),
        dataset: content_sha.clone(),
        tokenizer,
        algorithm: "chuk-mlx-token-budget@1.0.0".into(),
        seed: "42".into(),
        params: serde_json::json!({ "token_budget": 512 }),
    };
    let (plan_jcs, plan_sha) = plan.canonical().unwrap();

    // Byte server: serves the shard at /{sha} (tampered variant flips bytes
    // AFTER the catalog recorded the true sha — the poisoned-mirror case).
    let served = if tamper {
        let mut b = shard_bytes.clone();
        b[0] ^= 0xFF;
        b
    } else {
        shard_bytes.clone()
    };
    let served = Arc::new(served);
    let bytes_app = Router::new().route(
        "/{sha}",
        get(move || {
            let served = served.clone();
            async move { (*served).clone() }
        }),
    );
    let bytes_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bytes_url = format!("http://{}", bytes_listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(bytes_listener, bytes_app).await.unwrap() });

    // Seed the catalog directly through the store (registration paths are
    // covered by the controlplane's own tests).
    for (sha, schema, jcs) in [
        (&content_sha, chuk_datasets_core::MANIFEST_CORE_SCHEMA, &manifest_jcs),
        (&lengths_sha, chuk_datasets_core::LENGTH_CACHE_SCHEMA, &cache_jcs),
    ] {
        st.upsert_content(&ContentRow {
            content_sha: sha.clone(),
            schema: schema.to_string(),
            manifest_jcs: jcs.clone(),
            envelope_json: "{}".into(),
            verification: "verified-2run".into(),
        })
        .await
        .unwrap();
    }
    let ds = DatasetRow {
        id: "DS-1".into(),
        name: "tinystories".into(),
        class: "pretrain-stream".into(),
        description: String::new(),
    };
    st.create_dataset(&ds).await.unwrap();
    st.register_version(
        &VersionRow {
            id: "DSV-1".into(),
            version_id: "tok-v1".into(),
            content_sha: content_sha.clone(),
            provenance_json: "{}".into(),
            derived_from: None,
            tokenizer_sha: Some(hex::encode([5u8; 32])),
            lengths_sha: Some(lengths_sha.clone()),
        },
        &ds.id,
    )
    .await
    .unwrap();
    st.add_location(
        &content_sha,
        &LocationRow {
            role: "canonical".into(),
            backend: "r2".into(),
            uri: bytes_url,
            status: "live".into(),
        },
    )
    .await
    .unwrap();
    st.register_plan(&PlanRow {
        plan_sha: plan_sha.clone(),
        params_jcs: plan_jcs,
        dataset_sha: content_sha.clone(),
        algorithm: plan.algorithm.clone(),
        planset_id: None,
    })
    .await
    .unwrap();

    let cp_app = http::router(AppState { store: st, bootstrap_admin_token: None });
    let cp_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", cp_listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(cp_listener, cp_app).await.unwrap() });

    TestRig { base_url, shard_bytes, shard_sha, content_sha, plan_sha, lengths_sha }
}

fn tmp_cache_root(tag: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("chuk-client-e2e-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    p
}

#[tokio::test]
async fn resolve_fetch_verify_cache() {
    let rig = rig(false).await;
    let client = ResolveClient::new(&rig.base_url, None);

    // Resolve name@sha + plan.
    let resolved = client
        .resolve(&format!("tinystories@{}", rig.content_sha), Some(&rig.plan_sha))
        .await
        .unwrap();
    assert_eq!(resolved.content_sha, rig.content_sha);
    assert_eq!(resolved.verification, "verified-2run");
    assert_eq!(resolved.manifest.shards.len(), 1);
    assert_eq!(resolved.lengths_sha.as_deref(), Some(rig.lengths_sha.as_str()));
    let plan = resolved.plan.as_ref().unwrap();
    assert_eq!(plan.plan_sha, rig.plan_sha);
    assert_eq!(plan.params["seed"], serde_json::json!("42"));

    // Fetch → verify → cache.
    let root = tmp_cache_root("ok");
    let cache = ContentCache::new(&root);
    let fetcher = Fetcher::new(&client, &cache);
    let bytes = fetcher.shard(&resolved, &rig.shard_sha).await.unwrap();
    assert_eq!(bytes, rig.shard_bytes);
    assert!(cache.path_for(&rig.shard_sha).exists());

    // Second fetch is a cache hit — still correct even if the origin dies.
    let bytes2 = fetcher.all_shards(&resolved).await.unwrap();
    assert_eq!(bytes2, vec![rig.shard_bytes.clone()]);

    // Floating refs and foreign shards are refused client-side.
    assert!(client.resolve("tinystories", None).await.is_err());
    assert!(fetcher.shard(&resolved, &hex::encode([9u8; 32])).await.is_err());
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn tampered_bytes_are_structurally_refused() {
    let rig = rig(true).await;
    let client = ResolveClient::new(&rig.base_url, None);
    let resolved = client.resolve(&rig.content_sha, None).await.unwrap();

    let root = tmp_cache_root("tamper");
    let cache = ContentCache::new(&root);
    let fetcher = Fetcher::new(&client, &cache);
    let err = fetcher.shard(&resolved, &rig.shard_sha).await.unwrap_err();
    assert!(
        matches!(err, chuk_datasets_client::ClientError::ShaMismatch { .. }),
        "got {err:?}"
    );
    // Nothing may be cached from a refused fetch.
    assert!(!cache.path_for(&rig.shard_sha).exists());
    let _ = std::fs::remove_dir_all(root);
}

#[tokio::test]
async fn credentialed_resolve_and_auth_refusal() {
    // A control plane WITH keys: unauthenticated resolve must 401; the
    // credentialed client succeeds — exercising the bearer path.
    let st = store::open("sqlite::memory:").await.unwrap();
    st.create_api_key(&chuk_datasets_controlplane::store::ApiKeyRow {
        id: "KEY-1".into(),
        name: "worker".into(),
        key_sha256: chuk_datasets_controlplane::auth::token_sha256("grant-abc"),
        scopes: vec!["read".into()],
        created_by: "test".into(),
    })
    .await
    .unwrap();
    let bytes = b"shardbytes".to_vec();
    let shard_sha = sha256_hex(&bytes);
    let manifest = ManifestCore::new(vec![ShardEntry {
        sha256: shard_sha,
        size: bytes.len().to_string(),
        offset: "0".into(),
    }]);
    let (jcs, content_sha) = manifest.canonical().unwrap();
    st.upsert_content(&ContentRow {
        content_sha: content_sha.clone(),
        schema: chuk_datasets_core::MANIFEST_CORE_SCHEMA.into(),
        manifest_jcs: jcs,
        envelope_json: "{}".into(),
        verification: "single-dump".into(),
    })
    .await
    .unwrap();
    let app = http::router(AppState { store: st, bootstrap_admin_token: None });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let anon = ResolveClient::new(&base, None);
    let err = anon.resolve(&content_sha, None).await.unwrap_err();
    assert!(matches!(err, chuk_datasets_client::ClientError::Resolve { status: 401, .. }));

    let cred = ResolveClient::new(format!("{base}/"), Some("grant-abc".into()));
    assert_eq!(cred.base_url(), base, "trailing slash trimmed");
    let resolved = cred.resolve(&content_sha, None).await.unwrap();
    assert_eq!(resolved.verification, "single-dump");
    assert!(resolved.lengths_sha.is_none());
    assert!(resolved.plan.is_none());
}

#[tokio::test]
async fn malformed_and_lying_servers_are_refused() {
    // A server that returns unparseable JSON, and one that answers with a
    // DIFFERENT content_sha than asked (the echo-check).
    let lying_sha = hex::encode([7u8; 32]);
    let lie = serde_json::json!({
        "content_sha": lying_sha, "schema": "chuk-manifest-core-1",
        "verification": "single-dump",
        "manifest": { "schema": "chuk-manifest-core-1", "shards": [] },
        "locations": []
    });
    let app = Router::new()
        .route("/v1/resolve", get(move || {
            let lie = lie.clone();
            async move { axum::Json(lie) }
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = ResolveClient::new(&base, None);
    let asked = hex::encode([8u8; 32]);
    let err = client.resolve(&asked, None).await.unwrap_err();
    assert!(matches!(err, chuk_datasets_client::ClientError::Malformed(_)), "{err:?}");

    let garbage_app = Router::new().route("/v1/resolve", get(|| async { "not json" }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, garbage_app).await.unwrap() });
    let client = ResolveClient::new(&base, None);
    let err = client.resolve(&asked, None).await.unwrap_err();
    assert!(matches!(err, chuk_datasets_client::ClientError::Malformed(_)), "{err:?}");
}

#[tokio::test]
async fn unfetchable_and_dead_locations() {
    // s3:// canonical (pre-PIN-6) → NoFetchableLocation; but a live https
    // mirror is used as fallback; a 404ing origin is an Http error.
    let rig = rig(false).await;
    let st = store::open("sqlite::memory:").await.unwrap();
    let bytes = b"mirror bytes".to_vec();
    let shard_sha = sha256_hex(&bytes);
    let manifest = ManifestCore::new(vec![ShardEntry {
        sha256: shard_sha.clone(),
        size: bytes.len().to_string(),
        offset: "0".into(),
    }]);
    let (jcs, content_sha) = manifest.canonical().unwrap();
    st.upsert_content(&ContentRow {
        content_sha: content_sha.clone(),
        schema: chuk_datasets_core::MANIFEST_CORE_SCHEMA.into(),
        manifest_jcs: jcs,
        envelope_json: "{}".into(),
        verification: "single-dump".into(),
    })
    .await
    .unwrap();
    st.add_location(
        &content_sha,
        &LocationRow {
            role: "canonical".into(),
            backend: "r2".into(),
            uri: "s3://chuk-datasets/x".into(),
            status: "live".into(),
        },
    )
    .await
    .unwrap();
    let app = http::router(AppState { store: st.clone(), bootstrap_admin_token: None });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let client = ResolveClient::new(&base, None);
    let root = tmp_cache_root("locations");
    let cache = ContentCache::new(&root);
    let fetcher = Fetcher::new(&client, &cache);

    // Only s3:// → refuse with the PIN-6 message.
    let resolved = client.resolve(&content_sha, None).await.unwrap();
    let err = fetcher.shard(&resolved, &shard_sha).await.unwrap_err();
    assert!(
        matches!(err, chuk_datasets_client::ClientError::NoFetchableLocation { .. }),
        "{err:?}"
    );

    // Add an https mirror serving the bytes: fallback works.
    let served = std::sync::Arc::new(bytes.clone());
    let bytes_app = Router::new().route(
        "/{sha}",
        get(move || {
            let served = served.clone();
            async move { (*served).clone() }
        }),
    );
    let bl = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mirror_url = format!("http://{}", bl.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(bl, bytes_app).await.unwrap() });
    st.add_location(
        &content_sha,
        &LocationRow {
            role: "mirror".into(),
            backend: "hf".into(),
            uri: mirror_url,
            status: "live".into(),
        },
    )
    .await
    .unwrap();
    let resolved = client.resolve(&content_sha, None).await.unwrap();
    assert_eq!(fetcher.shard(&resolved, &shard_sha).await.unwrap(), bytes);

    // Dead origin: 404 from the byte server is an Http error, nothing cached.
    let dead_app = Router::new();
    let dl = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_url = format!("http://{}", dl.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(dl, dead_app).await.unwrap() });
    let rig_client = ResolveClient::new(&rig.base_url, None);
    let mut resolved2 = rig_client.resolve(&rig.content_sha, None).await.unwrap();
    resolved2.locations[0].uri = dead_url;
    let root2 = tmp_cache_root("dead");
    let cache2 = ContentCache::new(&root2);
    let fetcher2 = Fetcher::new(&rig_client, &cache2);
    let err = fetcher2.shard(&resolved2, &rig.shard_sha).await.unwrap_err();
    assert!(matches!(err, chuk_datasets_client::ClientError::Http(_)), "{err:?}");
    assert!(!cache2.path_for(&rig.shard_sha).exists());
    let _ = std::fs::remove_dir_all(root);
    let _ = std::fs::remove_dir_all(root2);
}

#[tokio::test]
async fn resolve_reports_plan_dataset_mismatch() {
    let rig = rig(false).await;
    let client = ResolveClient::new(&rig.base_url, None);
    // A plan sha that isn't registered → server 404 surfaces as Resolve error.
    let err = client
        .resolve(&rig.content_sha, Some(&hex::encode([1u8; 32])))
        .await
        .unwrap_err();
    assert!(matches!(err, chuk_datasets_client::ClientError::Resolve { status: 404, .. }));
}
