//! The resolve call (spec §6): `(dataset ref, plan?) → manifest + locations`,
//! callable at any time with the worker's credential — dispatch pre-warms it,
//! URL expiry re-runs it.

use serde::Deserialize;

use crate::error::ClientError;

#[derive(Debug, Clone, Deserialize)]
pub struct ResolvedContent {
    pub content_sha: String,
    pub schema: String,
    pub verification: String,
    pub manifest: Manifest,
    pub locations: Vec<Location>,
    #[serde(default)]
    pub lengths_sha: Option<String>,
    #[serde(default)]
    pub plan: Option<ResolvedPlan>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub shards: Vec<Shard>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Shard {
    pub sha256: String,
    pub size: String,
    pub offset: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Location {
    pub role: String,
    pub backend: String,
    pub uri: String,
    pub status: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResolvedPlan {
    pub plan_sha: String,
    pub params: serde_json::Value,
}

#[derive(Clone)]
pub struct ResolveClient {
    base_url: String,
    credential: Option<String>,
    http: reqwest::Client,
}

impl ResolveClient {
    pub fn new(base_url: impl Into<String>, credential: Option<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            credential,
            http: reqwest::Client::new(),
        }
    }

    /// `dataset` is `<name>@<content_sha>` or a bare sha (concrete shas only —
    /// the server refuses floating refs, and so do we).
    pub async fn resolve(
        &self,
        dataset: &str,
        plan: Option<&str>,
    ) -> Result<ResolvedContent, ClientError> {
        let mut url = format!("{}/v1/resolve?dataset={dataset}", self.base_url);
        if let Some(plan) = plan {
            url.push_str(&format!("&plan={plan}"));
        }
        let mut req = self.http.get(&url);
        if let Some(cred) = &self.credential {
            req = req.bearer_auth(cred);
        }
        let res = req.send().await.map_err(|e| ClientError::Http(e.to_string()))?;
        let status = res.status();
        let body = res.text().await.map_err(|e| ClientError::Http(e.to_string()))?;
        if !status.is_success() {
            return Err(ClientError::Resolve { status: status.as_u16(), body });
        }
        let resolved: ResolvedContent =
            serde_json::from_str(&body).map_err(|e| ClientError::Malformed(e.to_string()))?;
        // Belt and braces: what came back must be the identity we asked for.
        let asked = dataset.rsplit_once('@').map(|(_, s)| s).unwrap_or(dataset);
        if resolved.content_sha != asked {
            return Err(ClientError::Malformed(format!(
                "asked for {asked}, server returned {}",
                resolved.content_sha
            )));
        }
        Ok(resolved)
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub(crate) fn http(&self) -> &reqwest::Client {
        &self.http
    }
}
