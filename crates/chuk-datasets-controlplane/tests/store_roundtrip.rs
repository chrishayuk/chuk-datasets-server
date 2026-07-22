//! Backend-generic store round-trip. Runs in-process against SQLite always;
//! the same round-trip runs against real Postgres (Neon-compatible) via the
//! `pg_live` test below — #[ignore]d locally, exercised in CI against a
//! throwaway Postgres service (chuk-train pattern).

use chuk_datasets_controlplane::store::{
    self, AddLocationOutcome, ApiKeyRow, CollectionMemberRow, CollectionRow, ContentRow,
    DatasetRow, LocationRow, PlanRow, PlansetRow, Store, VersionRow,
};

fn sha(n: u8) -> String {
    hex::encode([n; 32])
}

async fn roundtrip(store: &dyn Store) {
    // Datasets: create, conflict, list, get.
    let ds = DatasetRow {
        id: "DS-20260722-000000-00001".into(),
        name: "tinystories".into(),
        class: "pretrain-stream".into(),
        description: "reference corpus".into(),
    };
    assert!(store.create_dataset(&ds).await.unwrap());
    assert!(!store.create_dataset(&ds).await.unwrap(), "duplicate name must be rejected");
    assert_eq!(store.list_datasets().await.unwrap(), vec![ds.clone()]);
    assert_eq!(store.dataset_by_name("tinystories").await.unwrap(), Some(ds.clone()));
    assert_eq!(store.dataset_by_name("nope").await.unwrap(), None);

    // Content: upsert, dedup, verification never downgrades.
    let content = ContentRow {
        content_sha: sha(1),
        schema: "chuk-manifest-core-1".into(),
        manifest_jcs: r#"{"schema":"chuk-manifest-core-1","shards":[]}"#.into(),
        envelope_json: "{}".into(),
        verification: "verified-2run".into(),
    };
    store.upsert_content(&content).await.unwrap();
    let mut downgrade = content.clone();
    downgrade.verification = "single-dump".into();
    store.upsert_content(&downgrade).await.unwrap();
    let got = store.content(&sha(1)).await.unwrap().unwrap();
    assert_eq!(got.verification, "verified-2run", "verification must never downgrade");
    assert!(store.content_exists(&sha(1)).await.unwrap());
    assert!(!store.content_exists(&sha(9)).await.unwrap());
    assert_eq!(store.content(&sha(9)).await.unwrap(), None);

    // And it upgrades.
    let mut single = content.clone();
    single.content_sha = sha(2);
    single.verification = "single-dump".into();
    store.upsert_content(&single).await.unwrap();
    let mut upgrade = single.clone();
    upgrade.verification = "verified-sampled".into();
    store.upsert_content(&upgrade).await.unwrap();
    assert_eq!(store.content(&sha(2)).await.unwrap().unwrap().verification, "verified-sampled");

    // Versions: register, immutability conflict, listing.
    let v = VersionRow {
        id: "DSV-20260722-000000-00001".into(),
        version_id: "v11".into(),
        content_sha: sha(1),
        provenance_json: r#"{"source":"hf"}"#.into(),
        derived_from: None,
        tokenizer_sha: None,
        lengths_sha: None,
    };
    assert!(store.register_version(&v, &ds.id).await.unwrap());
    let mut dup = v.clone();
    dup.id = "DSV-20260722-000000-00002".into();
    assert!(!store.register_version(&dup, &ds.id).await.unwrap(), "versions are immutable");
    let versions = store.versions_of(&ds.id).await.unwrap();
    assert_eq!(versions.len(), 1);
    assert_eq!(versions[0].version_id, "v11");
    assert_eq!(versions[0].content_sha, sha(1));

    // Locations: one live canonical, second refused; mirrors fine.
    let canonical = LocationRow {
        role: "canonical".into(),
        backend: "r2".into(),
        uri: "s3://chuk-datasets/x".into(),
        status: "live".into(),
    };
    assert_eq!(store.add_location(&sha(1), &canonical).await.unwrap(), AddLocationOutcome::Added);
    assert_eq!(
        store.add_location(&sha(1), &canonical).await.unwrap(),
        AddLocationOutcome::CanonicalConflict,
        "exactly one live canonical (§4.5)"
    );
    let mirror = LocationRow {
        role: "mirror".into(),
        backend: "hf".into(),
        uri: "hf://datasets/chrishayuk/tinystories".into(),
        status: "live".into(),
    };
    assert_eq!(store.add_location(&sha(1), &mirror).await.unwrap(), AddLocationOutcome::Added);
    assert_eq!(store.locations(&sha(1)).await.unwrap().len(), 2);

    // Plans: idempotent register, fetch.
    let plan = PlanRow {
        plan_sha: sha(3),
        params_jcs: r#"{"schema":"chuk-plan-params-1"}"#.into(),
        dataset_sha: sha(1),
        algorithm: "shuffle-shard-pack@1.0.0".into(),
        planset_id: None,
    };
    store.register_plan(&plan).await.unwrap();
    store.register_plan(&plan).await.unwrap();
    assert_eq!(store.plan(&sha(3)).await.unwrap(), Some(plan));
    assert_eq!(store.plan(&sha(9)).await.unwrap(), None);

    // Length-cache pinning: a version with lengths_sha, found via content.
    let cache_row = ContentRow {
        content_sha: sha(7),
        schema: "chuk-length-cache-1".into(),
        manifest_jcs: r#"{"schema":"chuk-length-cache-1"}"#.into(),
        envelope_json: "{}".into(),
        verification: "verified-sampled".into(),
    };
    store.upsert_content(&cache_row).await.unwrap();
    assert_eq!(store.lengths_for_content(&sha(2)).await.unwrap(), None);
    let v2 = VersionRow {
        id: "DSV-20260722-000000-00003".into(),
        version_id: "tok-v1".into(),
        content_sha: sha(2),
        provenance_json: "{}".into(),
        derived_from: Some(sha(1)),
        tokenizer_sha: Some(sha(8)),
        lengths_sha: Some(sha(7)),
    };
    assert!(store.register_version(&v2, &ds.id).await.unwrap());
    assert_eq!(store.lengths_for_content(&sha(2)).await.unwrap(), Some(sha(7)));

    // PlanSets: register, name conflict, member listing.
    let ps = PlansetRow {
        id: "PLS-20260722-000000-00001".into(),
        name: "pe0".into(),
        spec_json: r#"{"seeds":[0,1]}"#.into(),
    };
    assert!(store.register_planset(&ps).await.unwrap());
    let mut dup = ps.clone();
    dup.id = "PLS-20260722-000000-00002".into();
    assert!(!store.register_planset(&dup).await.unwrap(), "planset names are unique");
    // spec is a JSONB column in Postgres, which reformats whitespace on
    // round-trip (unlike the TEXT columns every hashed form lives in) —
    // compare parsed values, not bytes.
    let got = store.planset(&ps.id).await.unwrap().unwrap();
    assert_eq!((got.id, got.name), (ps.id.clone(), ps.name.clone()));
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&got.spec_json).unwrap(),
        serde_json::from_str::<serde_json::Value>(&ps.spec_json).unwrap(),
    );
    assert_eq!(store.planset("PLS-nope").await.unwrap(), None);
    let member = PlanRow {
        plan_sha: sha(6),
        params_jcs: r#"{"schema":"chuk-plan-params-1"}"#.into(),
        dataset_sha: sha(1),
        algorithm: "shuffle-shard-pack@1.0.0".into(),
        planset_id: Some(ps.id.clone()),
    };
    store.register_plan(&member).await.unwrap();
    assert_eq!(store.planset_plans(&ps.id).await.unwrap(), vec![sha(6)]);
    assert!(store.planset_plans("PLS-nope").await.unwrap().is_empty());

    // Collections: register with members, idempotent, ordered read-back.
    let coll = CollectionRow {
        collection_sha: sha(4),
        name: Some("v12-training-data".into()),
        members_jcs: r#"{"schema":"chuk-collection-1"}"#.into(),
    };
    let members = vec![
        CollectionMemberRow { idx: 0, role: "pretrain".into(), dataset_sha: sha(1) },
        CollectionMemberRow { idx: 1, role: "midtrain".into(), dataset_sha: sha(2) },
    ];
    store.register_collection(&coll, &members).await.unwrap();
    store.register_collection(&coll, &members).await.unwrap();
    assert_eq!(store.collection(&sha(4)).await.unwrap(), Some(coll));
    assert_eq!(store.collection_members(&sha(4)).await.unwrap(), members);
    assert_eq!(store.collection(&sha(9)).await.unwrap(), None);

    // API keys.
    assert!(!store.any_active_keys().await.unwrap());
    store
        .create_api_key(&ApiKeyRow {
            id: "KEY-1".into(),
            name: "ci".into(),
            key_sha256: sha(5),
            scopes: vec!["read".into(), "write".into()],
            created_by: "bootstrap".into(),
        })
        .await
        .unwrap();
    assert!(store.any_active_keys().await.unwrap());
    assert_eq!(
        store.key_scopes(&sha(5)).await.unwrap(),
        Some(vec!["read".to_string(), "write".to_string()])
    );
    assert_eq!(store.key_scopes(&sha(9)).await.unwrap(), None);
}

#[tokio::test]
async fn sqlite_roundtrip() {
    let store = store::open("sqlite::memory:").await.unwrap();
    roundtrip(&*store).await;
}

/// Real-Postgres round-trip. Ignored unless CHUK_DATASETS_STORE points at a
/// throwaway Postgres (CI provides one): `cargo test pg_live -- --ignored`.
#[tokio::test]
#[ignore]
async fn pg_live_roundtrip() {
    let url = std::env::var("CHUK_DATASETS_STORE")
        .expect("pg_live needs CHUK_DATASETS_STORE=postgresql://…");
    assert!(url.starts_with("postgres"), "pg_live wants a postgres URL, got {url}");
    // Wipe so the round-trip is idempotent against a persistent throwaway DB
    // (CI gets a fresh service; local docker containers keep state).
    let pool = sqlx::PgPool::connect(&url).await.unwrap();
    sqlx::raw_sql(
        "DROP TABLE IF EXISTS collection_member, collection, plan, planset, location,
         dataset_version, dataset, content, api_key, app_user, team CASCADE",
    )
    .execute(&pool)
    .await
    .unwrap();
    let store = store::open(&url).await.unwrap();
    roundtrip(&*store).await;
}
