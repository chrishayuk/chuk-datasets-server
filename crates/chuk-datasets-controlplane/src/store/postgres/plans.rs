use anyhow::Result;
use async_trait::async_trait;

use super::PgStore;
use crate::store::{PlanRow, PlanStore, PlansetRow};

#[async_trait]
impl PlanStore for PgStore {
    async fn register_plan(&self, row: &PlanRow) -> Result<()> {
        sqlx::query(
            "INSERT INTO plan (plan_sha, params_jcs, dataset_sha, algorithm, planset_id)
             VALUES ($1, $2, $3, $4, $5) ON CONFLICT (plan_sha) DO NOTHING",
        )
        .bind(&row.plan_sha)
        .bind(&row.params_jcs)
        .bind(&row.dataset_sha)
        .bind(&row.algorithm)
        .bind(&row.planset_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    async fn plan(&self, plan_sha: &str) -> Result<Option<PlanRow>> {
        let row: Option<(String, String, String, Option<String>)> = sqlx::query_as(
            "SELECT params_jcs, dataset_sha, algorithm, planset_id FROM plan WHERE plan_sha = $1",
        )
        .bind(plan_sha)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|(params_jcs, dataset_sha, algorithm, planset_id)| PlanRow {
            plan_sha: plan_sha.to_string(),
            params_jcs,
            dataset_sha,
            algorithm,
            planset_id,
        }))
    }

    async fn register_planset(&self, row: &PlansetRow) -> Result<bool> {
        let res = sqlx::query(
            "INSERT INTO planset (id, name, spec) VALUES ($1, $2, $3::jsonb)
             ON CONFLICT (name) DO NOTHING",
        )
        .bind(&row.id)
        .bind(&row.name)
        .bind(&row.spec_json)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected() > 0)
    }

    async fn planset(&self, id: &str) -> Result<Option<PlansetRow>> {
        let row: Option<(String, String)> =
            sqlx::query_as("SELECT name, spec::text FROM planset WHERE id = $1")
                .bind(id)
                .fetch_optional(&self.pool)
                .await?;
        Ok(row.map(|(name, spec_json)| PlansetRow { id: id.to_string(), name, spec_json }))
    }

    async fn planset_plans(&self, id: &str) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT plan_sha FROM plan WHERE planset_id = $1 ORDER BY created_at, plan_sha",
        )
        .bind(id)
        .fetch_all(&self.pool)
        .await?;
        Ok(rows.into_iter().map(|(sha,)| sha).collect())
    }
}
