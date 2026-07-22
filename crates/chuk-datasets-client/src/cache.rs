//! Content-addressed local cache: `<root>/<sha[0..2]>/<sha>`.
//!
//! The contract (spec §6 worker client): fetch → verify → cache → refuse.
//! Bytes never land in the cache without their sha256 matching; a mismatch
//! is a structural refusal, not a warning. Cache hits are re-verified on
//! read by default — disk corruption gets the same refusal as a bad fetch.

use std::path::{Path, PathBuf};

use crate::error::ClientError;

pub struct ContentCache {
    root: PathBuf,
}

impl ContentCache {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn path_for(&self, sha: &str) -> PathBuf {
        self.root.join(&sha[..2]).join(sha)
    }

    /// Cached bytes for `sha`, verified on read. `Ok(None)` if absent.
    pub fn get(&self, sha: &str) -> Result<Option<Vec<u8>>, ClientError> {
        check_sha_arg(sha)?;
        let path = self.path_for(sha);
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(ClientError::Io(e.to_string())),
        };
        let got = chuk_datasets_core::sha256_hex(&bytes);
        if got != sha {
            // Corrupted cache entry: remove it and refuse — the caller can
            // re-fetch; serving unverified bytes is never an option.
            let _ = std::fs::remove_file(&path);
            return Err(ClientError::ShaMismatch {
                expected: sha.to_string(),
                got,
                origin: format!("cache entry {}", path.display()),
            });
        }
        Ok(Some(bytes))
    }

    /// Verify-then-store: bytes only land under their true sha, written via
    /// temp file + atomic rename so a crash never leaves a partial entry.
    pub fn put(&self, sha: &str, bytes: &[u8], origin: &str) -> Result<(), ClientError> {
        check_sha_arg(sha)?;
        let got = chuk_datasets_core::sha256_hex(bytes);
        if got != sha {
            return Err(ClientError::ShaMismatch {
                expected: sha.to_string(),
                got,
                origin: origin.to_string(),
            });
        }
        let path = self.path_for(sha);
        let dir = path.parent().expect("cache path has parent");
        std::fs::create_dir_all(dir).map_err(|e| ClientError::Io(e.to_string()))?;
        let tmp = dir.join(format!(".{sha}.tmp.{}", std::process::id()));
        std::fs::write(&tmp, bytes).map_err(|e| ClientError::Io(e.to_string()))?;
        std::fs::rename(&tmp, &path).map_err(|e| ClientError::Io(e.to_string()))?;
        Ok(())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
}

fn check_sha_arg(sha: &str) -> Result<(), ClientError> {
    if chuk_datasets_core::is_sha256_hex(sha) {
        Ok(())
    } else {
        Err(ClientError::BadRef(format!("not a sha256: {sha}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_cache() -> (tempdir::TempDirGuard, ContentCache) {
        let dir = tempdir::TempDirGuard::new("chuk-cache-test");
        let cache = ContentCache::new(dir.path().to_path_buf());
        (dir, cache)
    }

    // Minimal self-cleaning temp dir (std-only, no tempfile dep).
    mod tempdir {
        use std::path::{Path, PathBuf};
        pub struct TempDirGuard(PathBuf);
        impl TempDirGuard {
            pub fn new(prefix: &str) -> Self {
                let mut p = std::env::temp_dir();
                p.push(format!(
                    "{prefix}-{}-{:?}",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_nanos()
                ));
                std::fs::create_dir_all(&p).unwrap();
                Self(p)
            }
            pub fn path(&self) -> &Path {
                &self.0
            }
        }
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }

    #[test]
    fn round_trip_and_miss() {
        let (_g, cache) = tmp_cache();
        let bytes = b"hello shards".to_vec();
        let sha = chuk_datasets_core::sha256_hex(&bytes);
        assert_eq!(cache.get(&sha).unwrap(), None);
        cache.put(&sha, &bytes, "test").unwrap();
        assert_eq!(cache.get(&sha).unwrap(), Some(bytes));
    }

    #[test]
    fn put_refuses_wrong_sha() {
        let (_g, cache) = tmp_cache();
        let wrong = chuk_datasets_core::sha256_hex(b"other");
        let err = cache.put(&wrong, b"hello", "test").unwrap_err();
        assert!(matches!(err, ClientError::ShaMismatch { .. }));
        assert_eq!(cache.get(&wrong).unwrap(), None, "nothing must be written");
    }

    #[test]
    fn corrupted_entry_is_refused_and_evicted() {
        let (_g, cache) = tmp_cache();
        let bytes = b"good bytes".to_vec();
        let sha = chuk_datasets_core::sha256_hex(&bytes);
        cache.put(&sha, &bytes, "test").unwrap();
        std::fs::write(cache.path_for(&sha), b"tampered").unwrap();
        let err = cache.get(&sha).unwrap_err();
        assert!(matches!(err, ClientError::ShaMismatch { .. }));
        // Evicted: next get is a clean miss, so a re-fetch can heal it.
        assert_eq!(cache.get(&sha).unwrap(), None);
    }

    #[test]
    fn rejects_non_sha_refs() {
        let (_g, cache) = tmp_cache();
        assert!(matches!(cache.get("../etc/passwd"), Err(ClientError::BadRef(_))));
        assert!(matches!(cache.put("zz", b"x", "t"), Err(ClientError::BadRef(_))));
    }
}
