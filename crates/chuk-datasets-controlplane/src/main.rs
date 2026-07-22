use chuk_datasets_controlplane::{config::Config, http, store};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let _ = dotenvy::dotenv();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info".into()),
        )
        .init();

    let cfg = Config::from_env()?;
    tracing::info!(bind = %cfg.bind_addr, "starting chuk-datasets control plane");

    let store = store::open(&cfg.store_url).await?;
    let app = http::router(http::AppState {
        store,
        bootstrap_admin_token: cfg.bootstrap_admin_token,
    });

    let listener = tokio::net::TcpListener::bind(&cfg.bind_addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
