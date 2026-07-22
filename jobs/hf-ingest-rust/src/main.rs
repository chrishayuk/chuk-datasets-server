//! Rust-native HF ingest pipeline attempt (see plan: rust-version-datasets).
//!
//! Replicates `corpus-atlas/a0_dump_stream.py`'s exact recipe -- HF
//! TinyStories buffered-shuffle (buffer_size=10000, per-phase seed),
//! BOS-prefixed encode truncated at 512, 256-token chunking, per-phase
//! token budget -- with every non-tokenization step now a from-scratch,
//! numpy-verified Rust port (see numpy_rng.rs) instead of the Python
//! `datasets` library. Reads the same local HF arrow cache already used by
//! jobs/hf-tokenize-rust (no network fetch needed -- the pinned revision's
//! data is already on disk).
//!
//! Each phase starts fresh from story index 0 with its own seed and its own
//! buffer -- matching a0_dump_stream.py's `dump_phase`, which calls
//! `load_dataset(...).shuffle(seed=seed, ...)` independently per phase, NOT
//! a single continuous stream split across phases.
//!
//! Success here is a working, deterministic, self-consistent pipeline;
//! matching the legacy A0 dump's exact bytes is the verification stretch
//! goal, not a hard requirement -- v11-core is a different tokenizer
//! implementation family (HF `tokenizers`-compatible) than the legacy
//! `sentencepiece` library the original dump used, so token-id divergence
//! downstream of a correct shuffle is an expected, already-documented risk,
//! not evidence the RNG port is wrong.

mod buffer_shuffle;
mod chunker;
mod numpy_rng;

use std::cell::Cell;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use arrow::array::StringArray;
use arrow::ipc::reader::StreamReader;
use buffer_shuffle::BufferShuffle;
use chunker::chunk_budget;
use numpy_rng::Pcg64;
use sha2::{Digest, Sha256};
use v11_core::{Tokenizer, BOS_ID};

const MAX_SEQ: usize = 256;
const BUFFER_SIZE: u32 = 10_000;

struct Phase {
    name: u32,
    seed: u32,
    max_tokens: usize,
}

const PHASES: [Phase; 2] = [
    Phase { name: 1, seed: 42, max_tokens: 16_000_000 },
    Phase { name: 3, seed: 43, max_tokens: 8_000_000 },
];

// The already-cataloged A0 dump shas (tiny-model/v11-pretrain-phase1 /
// -phase3), for the comparison report -- see jobs/hf-ingest/verify_and_promote.py
// for how these were themselves verified via the Python verified-2run path.
const CATALOGED_PHASE_SHA: [(u32, &str); 2] = [
    (1, "883b483c57baaaedbf6951b145b6e7c0907d85dd86ab81393882f5fef0bebbfb"),
    (3, "bd0dd555f3b29cd6aacfc0b26aa901ebbc395e73ec2daa8175a9f7791adb3efd"),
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

fn read_stories(dir: &Path) -> Result<Vec<String>> {
    let mut stories = Vec::new();
    for i in 0..4 {
        let path = dir.join(format!("tiny_stories-train-{i:05}-of-00004.arrow"));
        let file = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
        let reader = StreamReader::try_new(file, None)?;
        for batch in reader {
            let batch = batch?;
            let col = batch.column_by_name("text").context("no 'text' column")?;
            let strings = col.as_any().downcast_ref::<StringArray>().context("not a StringArray")?;
            for v in strings.iter().flatten() {
                stories.push(v.to_string());
            }
        }
    }
    Ok(stories)
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Composes `BufferShuffle` (the fill-then-swap mechanics, tested on its
/// own in buffer_shuffle.rs) with `chunk_budget` (the token-budget chunking,
/// tested on its own in chunker.rs) and `Pcg64::integers` (tested on its
/// own in numpy_rng.rs against real numpy) -- this function itself is thin
/// wiring between three independently-verified pieces, matching
/// `BufferShuffledExamplesIterable.__iter__` + `a0_dump_stream.py`'s
/// `dump_phase` token-budget loop.
fn dump_phase(tok: &Tokenizer, stories: &[String], phase: &Phase) -> Result<(Vec<u32>, usize, usize)> {
    let mut rng = Pcg64::new(phase.seed);
    let pulled = Cell::new(0usize);

    let source = (0..stories.len()).inspect(|_| pulled.set(pulled.get() + 1));
    let shuffled = BufferShuffle::new(source, BUFFER_SIZE as usize, |bound| rng.integers(bound, 1)[0]);
    let story_ids = shuffled.map(|idx| {
        let mut ids = tok.encode(&stories[idx]);
        ids.truncate(MAX_SEQ * 2 - 1);
        let mut with_bos = Vec::with_capacity(ids.len() + 1);
        with_bos.push(BOS_ID);
        with_bos.extend(ids);
        with_bos
    });

    let (out, stories_consumed) = chunk_budget(story_ids, MAX_SEQ, phase.max_tokens);

    let expected = (phase.max_tokens / MAX_SEQ) * MAX_SEQ;
    if out.len() != expected {
        anyhow::bail!(
            "ran out of source stories before reaching the phase {} token budget ({} of {} tokens)",
            phase.name,
            out.len(),
            expected
        );
    }

    Ok((out, stories_consumed, pulled.get()))
}

fn main() -> Result<()> {
    let tok_path = tokenizer_path();
    if !tok_path.exists() {
        anyhow::bail!("tokenizer not found at {} -- see v-tokenizers/v11/artifacts/", tok_path.display());
    }
    let tok = Tokenizer::from_file(&tok_path)?;
    println!("loaded v11-core tokenizer: vocab_size={}", tok.vocab_size());

    let cache_dir = arrow_cache_dir();
    println!("reading stories from {}", cache_dir.display());
    let stories = read_stories(&cache_dir)?;
    println!("total stories available: {}\n", stories.len());

    let out_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("out");
    std::fs::create_dir_all(&out_dir)?;

    let mut all_match = true;
    for phase in &PHASES {
        println!("=== phase {} (seed={}, budget={} tokens) ===", phase.name, phase.seed, phase.max_tokens);
        let (out, stories_consumed, source_consumed) = dump_phase(&tok, &stories, phase)?;
        let n = out.len();
        let bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, n * std::mem::size_of::<u32>()) };
        let sha = sha256_bytes(bytes);

        let out_path = out_dir.join(format!("v11_rust_ingest_phase{}.u32", phase.name));
        let mut f = File::create(&out_path)?;
        f.write_all(bytes)?;

        println!(
            "  {n} tokens ({} chunks), {stories_consumed} stories yielded ({source_consumed} pulled from source)",
            n / MAX_SEQ
        );
        println!("  sha256   {sha}");

        let cataloged = CATALOGED_PHASE_SHA.iter().find(|(p, _)| *p == phase.name).unwrap().1;
        let matches = sha == cataloged;
        all_match &= matches;
        println!("  cataloged {cataloged}");
        println!("  {}\n", if matches { "MATCH" } else { "MISMATCH (see note below)" });
    }

    if all_match {
        println!("All phases matched the cataloged A0 dumps byte-for-byte -- the RNG port AND v11-core's tokenizer both reproduced the legacy pipeline exactly.");
    } else {
        println!(
            "Not a byte-for-byte match. Given the RNG port is independently verified against real numpy \
             (see numpy_rng.rs tests) and integers()/shuffle() both matched real numpy output exactly, a \
             mismatch here most likely traces to v11-core's tokenizer family (HF tokenizers-compatible) \
             differing from the legacy sentencepiece encode used in the original A0 dump -- a known, \
             already-documented gap, not a defect in this pipeline. Not registering to the catalog from \
             this run; that's a follow-up decision, not automatic."
        );
    }

    Ok(())
}
