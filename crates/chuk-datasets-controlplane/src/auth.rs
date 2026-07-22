//! Bearer-key auth with the sibling scope model (spec §6/§7.5):
//! keys stored as sha256 only; scopes read | write | admin; admin implies all.
//! Reads are open while no keys exist (local dev); writes never are — the
//! bootstrap admin token covers first-key minting on a fresh deployment and
//! is ignored the moment a real key exists.

use axum::http::HeaderMap;
use sha2::{Digest, Sha256};

use crate::error::ApiError;
use crate::store::Store;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Read,
    Write,
    Admin,
}

impl Scope {
    pub fn as_str(self) -> &'static str {
        match self {
            Scope::Read => "read",
            Scope::Write => "write",
            Scope::Admin => "admin",
        }
    }
}

fn bearer(headers: &HeaderMap) -> Option<String> {
    headers
        .get(axum::http::header::AUTHORIZATION)?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")
        .map(str::to_string)
}

pub fn token_sha256(token: &str) -> String {
    hex::encode(Sha256::digest(token.as_bytes()))
}

pub async fn require_scope(
    store: &dyn Store,
    bootstrap_admin_token: Option<&str>,
    headers: &HeaderMap,
    scope: Scope,
) -> Result<(), ApiError> {
    let token = bearer(headers);
    let any_keys = store.any_active_keys().await?;

    if let Some(token) = &token {
        if !any_keys {
            if let Some(boot) = bootstrap_admin_token {
                if constant_time_eq(token.as_bytes(), boot.as_bytes()) {
                    return Ok(());
                }
            }
        }
        if let Some(scopes) = store.key_scopes(&token_sha256(token)).await? {
            let ok = scopes.iter().any(|s| s == scope.as_str())
                || scopes.iter().any(|s| s == Scope::Admin.as_str());
            if ok {
                return Ok(());
            }
            return Err(ApiError::Forbidden(format!("key lacks {} scope", scope.as_str())));
        }
        return Err(ApiError::Unauthorized("unknown or revoked key".into()));
    }

    if scope == Scope::Read && !any_keys {
        return Ok(());
    }
    Err(ApiError::Unauthorized("bearer token required".into()))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{self, ApiKeyRow};
    use axum::http::HeaderValue;

    fn headers_with(token: Option<&str>) -> HeaderMap {
        let mut h = HeaderMap::new();
        if let Some(t) = token {
            h.insert(
                axum::http::header::AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {t}")).unwrap(),
            );
        }
        h
    }

    #[tokio::test]
    async fn open_read_only_while_no_keys() {
        let st = store::open("sqlite::memory:").await.unwrap();
        assert!(require_scope(&*st, None, &headers_with(None), Scope::Read).await.is_ok());
        assert!(require_scope(&*st, None, &headers_with(None), Scope::Write).await.is_err());
        assert!(require_scope(&*st, None, &headers_with(None), Scope::Admin).await.is_err());
    }

    #[tokio::test]
    async fn bootstrap_token_works_only_before_first_key() {
        let st = store::open("sqlite::memory:").await.unwrap();
        let boot = Some("boot-secret");
        let h = headers_with(Some("boot-secret"));
        assert!(require_scope(&*st, boot, &h, Scope::Admin).await.is_ok());

        st.create_api_key(&ApiKeyRow {
            id: "KEY-1".into(),
            name: "first".into(),
            key_sha256: token_sha256("real-key"),
            scopes: vec!["read".into()],
            created_by: "bootstrap".into(),
        })
        .await
        .unwrap();
        // Bootstrap token is dead now.
        assert!(require_scope(&*st, boot, &h, Scope::Admin).await.is_err());
        // And open reads are closed once keys exist.
        assert!(require_scope(&*st, boot, &headers_with(None), Scope::Read).await.is_err());
    }

    #[tokio::test]
    async fn scopes_enforced_and_admin_implies_all() {
        let st = store::open("sqlite::memory:").await.unwrap();
        for (key, scopes) in
            [("r", vec!["read"]), ("w", vec!["read", "write"]), ("a", vec!["admin"])]
        {
            st.create_api_key(&ApiKeyRow {
                id: format!("KEY-{key}"),
                name: key.into(),
                key_sha256: token_sha256(key),
                scopes: scopes.into_iter().map(String::from).collect(),
                created_by: "test".into(),
            })
            .await
            .unwrap();
        }
        let r = headers_with(Some("r"));
        let w = headers_with(Some("w"));
        let a = headers_with(Some("a"));
        assert!(require_scope(&*st, None, &r, Scope::Read).await.is_ok());
        assert!(matches!(
            require_scope(&*st, None, &r, Scope::Write).await,
            Err(ApiError::Forbidden(_))
        ));
        assert!(require_scope(&*st, None, &w, Scope::Write).await.is_ok());
        assert!(matches!(
            require_scope(&*st, None, &w, Scope::Admin).await,
            Err(ApiError::Forbidden(_))
        ));
        for scope in [Scope::Read, Scope::Write, Scope::Admin] {
            assert!(require_scope(&*st, None, &a, scope).await.is_ok());
        }
        // Unknown token is 401, not 403.
        assert!(matches!(
            require_scope(&*st, None, &headers_with(Some("nope")), Scope::Read).await,
            Err(ApiError::Unauthorized(_))
        ));
    }
}
