# Builds on Fly's x86_64 Linux builder. The control plane runs inside this
# image; the worker client ships as a crate linked by the harness's worker
# (spec §6), so no extra binaries are baked here.
FROM rust:1-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release -p chuk-datasets-controlplane

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/target/release/chuk-datasets-controlplane /usr/local/bin/chuk-datasets-controlplane
# Store comes from CHUK_DATASETS_STORE at runtime (Neon via `fly secrets`);
# no image-level default so nothing silently shadows the secret.
EXPOSE 8460
CMD ["chuk-datasets-controlplane"]
