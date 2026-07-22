//! Postgres backend: production (Neon serverless Postgres via a pooled
//! endpoint, `postgresql://…?sslmode=require` from fly secrets). Same shape
//! as the SQLite schema with native types; JSON-valued columns are JSONB.
//! Schema applies idempotently at open — a deploy is the migration.

mod auth;
mod collections;
mod content;
mod datasets;
mod plans;

use anyhow::Result;
use sqlx::postgres::PgPoolOptions;
use sqlx::PgPool;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS content (
    content_sha   TEXT PRIMARY KEY,
    schema        TEXT NOT NULL,
    manifest_jcs  TEXT NOT NULL,
    envelope      JSONB NOT NULL DEFAULT '{}'::jsonb,
    verification  TEXT NOT NULL DEFAULT 'single-dump'
                  CHECK (verification IN ('verified-2run','verified-sampled','single-dump')),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS dataset (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    class       TEXT NOT NULL
                CHECK (class IN ('pretrain-stream','eval-set','probe-corpus',
                                 'midtrain-corpus','raw-source')),
    description TEXT NOT NULL DEFAULT '',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS dataset_version (
    id            TEXT PRIMARY KEY,
    dataset_id    TEXT NOT NULL REFERENCES dataset(id),
    version_id    TEXT NOT NULL,
    content_sha   TEXT NOT NULL REFERENCES content(content_sha),
    provenance    JSONB NOT NULL,
    derived_from  TEXT REFERENCES content(content_sha),
    tokenizer_sha TEXT,
    lengths_sha   TEXT REFERENCES content(content_sha),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (dataset_id, version_id)
);
CREATE INDEX IF NOT EXISTS idx_dataset_version_content ON dataset_version(content_sha);

CREATE TABLE IF NOT EXISTS location (
    id          BIGSERIAL PRIMARY KEY,
    content_sha TEXT NOT NULL REFERENCES content(content_sha),
    role        TEXT NOT NULL CHECK (role IN ('canonical','mirror','archive')),
    backend     TEXT NOT NULL,
    uri         TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'live' CHECK (status IN ('live','retired')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_location_one_live_canonical
    ON location(content_sha) WHERE role = 'canonical' AND status = 'live';

CREATE TABLE IF NOT EXISTS planset (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    spec       JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS plan (
    plan_sha    TEXT PRIMARY KEY,
    params_jcs  TEXT NOT NULL,
    dataset_sha TEXT NOT NULL REFERENCES content(content_sha),
    algorithm   TEXT NOT NULL,
    planset_id  TEXT REFERENCES planset(id),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_plan_dataset ON plan(dataset_sha);

CREATE TABLE IF NOT EXISTS collection (
    collection_sha TEXT PRIMARY KEY,
    name           TEXT UNIQUE,
    members_jcs    TEXT NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS collection_member (
    collection_sha TEXT NOT NULL REFERENCES collection(collection_sha),
    idx            INT NOT NULL,
    role           TEXT NOT NULL,
    dataset_sha    TEXT NOT NULL REFERENCES content(content_sha),
    PRIMARY KEY (collection_sha, idx)
);
CREATE INDEX IF NOT EXISTS idx_collection_member_dataset ON collection_member(dataset_sha);

CREATE TABLE IF NOT EXISTS team (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS app_user (
    id         TEXT PRIMARY KEY,
    team_id    TEXT REFERENCES team(id),
    email      TEXT NOT NULL UNIQUE,
    role       TEXT NOT NULL DEFAULT 'member'
               CHECK (role IN ('viewer','member','maintainer','owner')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS api_key (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    key_sha256  TEXT NOT NULL UNIQUE,
    scopes      JSONB NOT NULL,
    created_by  TEXT NOT NULL DEFAULT 'bootstrap',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked_at  TIMESTAMPTZ
);
"#;

pub struct PgStore {
    pub(crate) pool: PgPool,
}

impl PgStore {
    pub async fn open(url: &str) -> Result<Self> {
        let pool = PgPoolOptions::new().max_connections(8).connect(url).await?;
        sqlx::raw_sql(SCHEMA).execute(&pool).await?;
        Ok(Self { pool })
    }
}
