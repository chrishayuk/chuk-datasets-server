//! Rust-native tokenized derived dataset job (see plan: rust-version-datasets).
//!
//! Reads the already-local HF TinyStories arrow cache (registered as
//! tiny-model/tinystories-raw), tokenizes each story with v11-core (pure
//! Rust, no Python), chunks into 256-token sequences at the same 16M/8M
//! phase budgets used throughout this funnel, and registers the result as a
//! new derived dataset. Not a bit-reproduction attempt -- v11-core is
//! documented byte-identical to `transformers.AutoTokenizer`, a different
//! reference implementation than the legacy `sentencepiece` library the
//! original A0 dump used, so different bytes here are expected, not a bug.

mod chunker;

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use arrow::array::StringArray;
use arrow::ipc::reader::StreamReader;
use chuk_datasets_core::{ManifestCore, ShardEntry};
use chunker::{chunk_budget, urlencode_path};
use sha2::{Digest, Sha256};
use v11_core::{Tokenizer, BOS_ID};

const MAX_SEQ: usize = 256;
const CONTROL_PLANE: &str = "https://chuk-datasets.fly.dev";

struct Phase {
    name: u32,
    max_tokens: usize,
}

// Phases consume non-overlapping, consecutive slices of the file-order
// stream (phase 3 continues where phase 1 left off) -- deliberately not a
// shuffle (this is a new recipe, not a G0-style reproduction), but must
// still not double-consume the same stories across phases.
const PHASES: [Phase; 2] = [
    Phase { name: 1, max_tokens: 16_000_000 },
    Phase { name: 3, max_tokens: 8_000_000 },
];

fn arrow_cache_dir() -> PathBuf {
    let home = std::env::var("HOME").expect("HOME not set");
    Path::new(&home).join(
        ".cache/huggingface/datasets/roneneldan___tiny_stories/default/0.0.0/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
    )
}

fn tokenizer_path() -> PathBuf {
    let home = std::env::var("HOME").expect("HOME not set");
    Path::new(&home).join("chris-source/v-tokenizers/v11/artifacts/v11.vocab.bin")
}

/// Read all "text" column values from the 4 train-split arrow files, in file
/// order then row order -- the file order itself (00000..00003) is the
/// dataset's on-disk shard order, a fixed, deterministic sequence, not a
/// shuffle. This job defines its own recipe; it doesn't need to reproduce
/// HF's streaming-shuffle order.
fn read_stories(dir: &Path) -> Result<Vec<String>> {
    let mut stories = Vec::new();
    for i in 0..4 {
        let path = dir.join(format!("tiny_stories-train-{i:05}-of-00004.arrow"));
        let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let reader = StreamReader::try_new(file, None)
            .with_context(|| format!("reading arrow IPC stream {}", path.display()))?;
        for batch in reader {
            let batch = batch?;
            let col = batch
                .column_by_name("text")
                .context("no 'text' column in arrow batch")?;
            let strings = col
                .as_any()
                .downcast_ref::<StringArray>()
                .context("'text' column is not a StringArray")?;
            for v in strings.iter().flatten() {
                stories.push(v.to_string());
            }
        }
        println!("  read shard {i}: {} stories so far", stories.len());
    }
    Ok(stories)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher)?;
    Ok(hex::encode(hasher.finalize()))
}

/// Dumps one phase starting at `stories[*cursor..]`, advancing `*cursor` by
/// the number of stories actually consumed so the next phase continues from
/// there -- phases must not overlap.
fn dump_phase(tok: &Tokenizer, stories: &[String], cursor: &mut usize, phase: &Phase, out_dir: &Path) -> Result<(String, PathBuf, u64)> {
    let story_ids = stories[*cursor..].iter().map(|story| {
        let mut ids = tok.encode(story);
        ids.truncate(MAX_SEQ * 2 - 1);
        let mut with_bos = Vec::with_capacity(ids.len() + 1);
        with_bos.push(BOS_ID);
        with_bos.extend(ids);
        with_bos
    });
    let (out, stories_consumed) = chunk_budget(story_ids, MAX_SEQ, phase.max_tokens);
    *cursor += stories_consumed;

    let n = out.len();
    println!(
        "  phase {}: {n} tokens ({} chunks), {stories_consumed} stories consumed",
        phase.name,
        n / MAX_SEQ
    );
    assert_eq!(n, (phase.max_tokens / MAX_SEQ) * MAX_SEQ, "phase {} token count mismatch", phase.name);

    let out_path = out_dir.join(format!("v11_rust_tokenized_phase{}.u32", phase.name));
    let mut f = File::create(&out_path)?;
    let bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(out.as_ptr() as *const u8, out.len() * std::mem::size_of::<u32>())
    };
    f.write_all(bytes)?;
    f.flush()?;
    let size = bytes.len() as u64;
    let sha = sha256_file(&out_path)?;
    println!("  phase {} sha256 {sha}", phase.name);
    Ok((sha, out_path, size))
}

fn register(name: &str, sha: &str, size: u64, path: &Path, derived_from: &str, tokenizer_sha: &str, token: &str) -> Result<()> {
    let manifest = ManifestCore::new(vec![ShardEntry { sha256: sha.to_string(), size: size.to_string(), offset: "0".to_string() }]);

    // Create the dataset (idempotent: 409 on already-exists is fine).
    let create_body = serde_json::json!({
        "name": name,
        "class": "pretrain-stream",
        "description": format!("Rust-native tokenized derived TinyStories ({name}), tokenized via v11-core (pure Rust), not the legacy sentencepiece pipeline."),
    });
    let resp = ureq::post(&format!("{CONTROL_PLANE}/v1/datasets"))
        .set("Authorization", &format!("Bearer {token}"))
        .send_json(create_body);
    match resp {
        Ok(_) => {}
        Err(ureq::Error::Status(409, _)) => {}
        Err(e) => bail!("create dataset {name} failed: {e}"),
    }

    let encoded_name = urlencode_path(name);
    let version_body = serde_json::json!({
        "version_id": "v1",
        "manifest_core": manifest,
        "provenance": {
            "source": "derived",
            "derived_from": derived_from,
            "script": "jobs/hf-tokenize-rust/src/main.rs",
            "note": "Rust-native tokenize job: reads the local HF arrow cache directly (file order, not HF's streaming shuffle -- this is a new recipe, not a G0-style reproduction), tokenizes via v11-core.",
        },
        "derived_from": derived_from,
        "tokenizer_sha": tokenizer_sha,
        "envelope": {"format": "u32-token-stream", "tokenizer_impl": "v11-core-rust"},
        "verification": "single-dump",
    });
    let resp = ureq::post(&format!("{CONTROL_PLANE}/v1/datasets/{encoded_name}/versions"))
        .set("Authorization", &format!("Bearer {token}"))
        .send_json(version_body);
    let body: serde_json::Value = match resp {
        Ok(r) => r.into_json()?,
        Err(ureq::Error::Status(409, r)) => {
            println!("  {name}: version already registered ({:?})", r.into_string());
            return Ok(());
        }
        Err(e) => bail!("register version for {name} failed: {e}"),
    };
    let content_sha = body["content_sha"].as_str().unwrap_or_default();
    println!("  {name}: registered, content_sha {content_sha}");

    let loc_body = serde_json::json!({
        "role": "canonical",
        "backend": "local",
        "uri": format!("file://{}", path.display()),
    });
    let resp = ureq::post(&format!("{CONTROL_PLANE}/v1/content/{content_sha}/locations"))
        .set("Authorization", &format!("Bearer {token}"))
        .send_json(loc_body);
    match resp {
        Ok(_) | Err(ureq::Error::Status(409, _)) => {}
        Err(e) => bail!("add location for {name} failed: {e}"),
    }
    Ok(())
}

fn main() -> Result<()> {
    let token = std::env::var("CHUK_DATASETS_TOKEN").context("CHUK_DATASETS_TOKEN not set")?;

    let derived_from = std::env::var("TINYSTORIES_RAW_CONTENT_SHA")
        .context("TINYSTORIES_RAW_CONTENT_SHA not set (content_sha of tiny-model/tinystories-raw)")?;

    let tok_path = tokenizer_path();
    if !tok_path.exists() {
        bail!("tokenizer not found at {} -- see v-tokenizers/v11/artifacts/", tok_path.display());
    }
    let tokenizer_sha = sha256_file(&tok_path)?;
    let tok = Tokenizer::from_file(&tok_path)?;
    println!("loaded v11-core tokenizer: vocab_size={} sha256={tokenizer_sha}", tok.vocab_size());

    let cache_dir = arrow_cache_dir();
    println!("reading stories from {}", cache_dir.display());
    let stories = read_stories(&cache_dir)?;
    println!("total stories: {}", stories.len());

    let out_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    std::fs::create_dir_all(&out_dir)?;

    let mut cursor = 0usize;
    for phase in &PHASES {
        let (sha, path, size) = dump_phase(&tok, &stories, &mut cursor, phase, &out_dir)?;
        let name = format!("tiny-model/v11-rust-tokenized-phase{}", phase.name);
        register(&name, &sha, size, &path, &derived_from, &tokenizer_sha, &token)?;
    }

    Ok(())
}
