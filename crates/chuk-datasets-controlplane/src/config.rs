//! Env-driven configuration, CHUK_DATASETS_* naming per spec §7.5.
//! `CHUK_DATASETS_STORE` mirrors the harness's `CHUK_TRAIN_STORE`:
//! `sqlite:` for local, `postgresql://…` (Neon) in production via fly secrets.

#[derive(Clone, Debug)]
pub struct Config {
    pub store_url: String,
    pub bind_addr: String,
    /// Bootstrap admin token: honored only while the api_key table is empty,
    /// so a fresh deployment can mint its first real key. Never a substitute
    /// for stored keys once any exist.
    pub bootstrap_admin_token: Option<String>,
}

impl Config {
    pub fn from_env() -> anyhow::Result<Self> {
        let store_url = std::env::var("CHUK_DATASETS_STORE")
            .map_err(|_| anyhow::anyhow!("CHUK_DATASETS_STORE must be set (sqlite:… or postgresql://…)"))?;
        let bind_addr =
            std::env::var("CHUK_DATASETS_BIND").unwrap_or_else(|_| "0.0.0.0:8460".to_string());
        let bootstrap_admin_token = std::env::var("CHUK_DATASETS_BOOTSTRAP_ADMIN_TOKEN").ok();
        Ok(Self { store_url, bind_addr, bootstrap_admin_token })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_store_url() {
        // Serialize env access: cargo runs tests in threads.
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::remove_var("CHUK_DATASETS_STORE");
        assert!(Config::from_env().is_err());

        std::env::set_var("CHUK_DATASETS_STORE", "sqlite::memory:");
        std::env::remove_var("CHUK_DATASETS_BIND");
        std::env::remove_var("CHUK_DATASETS_BOOTSTRAP_ADMIN_TOKEN");
        let cfg = Config::from_env().unwrap();
        assert_eq!(cfg.store_url, "sqlite::memory:");
        assert_eq!(cfg.bind_addr, "0.0.0.0:8460");
        assert!(cfg.bootstrap_admin_token.is_none());
        std::env::remove_var("CHUK_DATASETS_STORE");
    }

    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
}
