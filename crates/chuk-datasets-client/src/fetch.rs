//! Fetch shards through the cache: cache hit (re-verified) or fetch from the
//! canonical location, verify, store, return. The server is never in the
//! data path — bytes come from the location URI (presigned URLs once PIN-6
//! lands; any https URL today).

use crate::cache::ContentCache;
use crate::error::ClientError;
use crate::resolve::{Location, ResolveClient, ResolvedContent};

/// Pick the location a shard should be fetched from: the live canonical
/// location first, then live mirrors — first one with a fetchable (http/https)
/// scheme wins. Shared by [`Fetcher::shard`] and any caller (e.g. a dispatcher
/// pre-warming fetch URLs) that needs the same policy without downloading
/// bytes itself.
pub fn fetchable_location<'a>(resolved: &'a ResolvedContent, shard_sha: &str) -> Result<&'a Location, ClientError> {
    let mut candidates: Vec<&Location> = resolved
        .locations
        .iter()
        .filter(|l| l.status == "live" && l.role == "canonical")
        .collect();
    candidates.extend(resolved.locations.iter().filter(|l| l.status == "live" && l.role == "mirror"));
    candidates
        .into_iter()
        .find(|l| l.uri.starts_with("https://") || l.uri.starts_with("http://"))
        .ok_or_else(|| ClientError::NoFetchableLocation {
            sha: shard_sha.to_string(),
            reason: "no live location with a fetchable scheme (presign lands with PIN-6)".to_string(),
        })
}

/// Refuse a `shard_sha` that isn't listed in this manifest — a caller
/// argument-sanity check, independent of content-hash verification.
fn ensure_in_manifest(resolved: &ResolvedContent, shard_sha: &str) -> Result<(), ClientError> {
    if !resolved.manifest.shards.iter().any(|s| s.sha256 == shard_sha) {
        return Err(ClientError::BadRef(format!(
            "shard {shard_sha} is not in manifest {}",
            resolved.content_sha
        )));
    }
    Ok(())
}

/// The URL one shard is fetched from, given its resolved content + a chosen
/// location — `<location>/<shard_sha>`, the convention [`Fetcher::shard`]
/// fetches from and [`ContentCache`] mirrors on disk.
pub fn shard_url(resolved: &ResolvedContent, shard_sha: &str) -> Result<String, ClientError> {
    ensure_in_manifest(resolved, shard_sha)?;
    let location = fetchable_location(resolved, shard_sha)?;
    Ok(format!("{}/{shard_sha}", location.uri.trim_end_matches('/')))
}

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
    /// mirrors with fetchable schemes. Manifest membership is checked even
    /// on a cache hit — a cached sha from an unrelated manifest should still
    /// be refused as a caller error, not silently served.
    pub async fn shard(
        &self,
        resolved: &ResolvedContent,
        shard_sha: &str,
    ) -> Result<Vec<u8>, ClientError> {
        ensure_in_manifest(resolved, shard_sha)?;
        if let Some(bytes) = self.cache.get(shard_sha)? {
            return Ok(bytes);
        }
        let url = shard_url(resolved, shard_sha)?;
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
