//! Fetch shards through the cache: cache hit (re-verified) or fetch from the
//! canonical location, verify, store, return. The server is never in the
//! data path — bytes come from the location URI (presigned URLs once PIN-6
//! lands; any https URL today).

use crate::cache::ContentCache;
use crate::error::ClientError;
use crate::resolve::{ResolveClient, ResolvedContent};

pub struct Fetcher<'a> {
    client: &'a ResolveClient,
    cache: &'a ContentCache,
}

impl<'a> Fetcher<'a> {
    pub fn new(client: &'a ResolveClient, cache: &'a ContentCache) -> Self {
        Self { client, cache }
    }

    /// One shard by sha, honoring the resolved locations. Order of
    /// preference: cache, then the live canonical location, then live
    /// mirrors with fetchable schemes.
    pub async fn shard(
        &self,
        resolved: &ResolvedContent,
        shard_sha: &str,
    ) -> Result<Vec<u8>, ClientError> {
        if !resolved.manifest.shards.iter().any(|s| s.sha256 == shard_sha) {
            return Err(ClientError::BadRef(format!(
                "shard {shard_sha} is not in manifest {}",
                resolved.content_sha
            )));
        }
        if let Some(bytes) = self.cache.get(shard_sha)? {
            return Ok(bytes);
        }
        let mut candidates: Vec<&crate::resolve::Location> = resolved
            .locations
            .iter()
            .filter(|l| l.status == "live" && l.role == "canonical")
            .collect();
        candidates.extend(
            resolved.locations.iter().filter(|l| l.status == "live" && l.role == "mirror"),
        );
        let fetchable = candidates
            .iter()
            .find(|l| l.uri.starts_with("https://") || l.uri.starts_with("http://"));
        let location = fetchable.ok_or_else(|| ClientError::NoFetchableLocation {
            sha: shard_sha.to_string(),
            reason: format!(
                "{} location(s), none with a fetchable scheme (presign lands with PIN-6)",
                candidates.len()
            ),
        })?;
        let url = format!("{}/{shard_sha}", location.uri.trim_end_matches('/'));
        let res = self
            .client
            .http()
            .get(&url)
            .send()
            .await
            .map_err(|e| ClientError::Http(e.to_string()))?;
        if !res.status().is_success() {
            return Err(ClientError::Http(format!("GET {url} -> {}", res.status())));
        }
        let bytes = res.bytes().await.map_err(|e| ClientError::Http(e.to_string()))?.to_vec();
        // Verify-then-cache: put() refuses on mismatch, so bad bytes neither
        // land on disk nor reach the caller.
        self.cache.put(shard_sha, &bytes, &url)?;
        Ok(bytes)
    }

    /// All shards, in manifest order.
    pub async fn all_shards(
        &self,
        resolved: &ResolvedContent,
    ) -> Result<Vec<Vec<u8>>, ClientError> {
        let mut out = Vec::with_capacity(resolved.manifest.shards.len());
        for shard in &resolved.manifest.shards {
            out.push(self.shard(resolved, &shard.sha256).await?);
        }
        Ok(out)
    }
}
