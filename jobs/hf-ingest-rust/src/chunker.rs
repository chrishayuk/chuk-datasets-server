//! Pure token-budget chunking logic -- identical in shape to
//! `jobs/hf-tokenize-rust/src/chunker.rs`'s `chunk_budget` (duplicated
//! rather than shared: these are two independent standalone job crates by
//! design, see each crate's README for why, and this function is small
//! enough that a shared local dependency isn't worth the coupling).

/// Feeds pre-tokenized (BOS-prefixed, already truncated) story token-id
/// sequences through a running buffer, draining `max_seq`-sized chunks and
/// stopping once a chunk would push the total past `max_tokens` -- the
/// overshooting chunk and any leftover buffer are discarded, matching the
/// legacy `a0_dump_stream.py` behavior this recipe reproduces.
///
/// Returns `(dumped tokens, stories consumed from story_ids)`.
pub fn chunk_budget(
    story_ids: impl Iterator<Item = Vec<u32>>,
    max_seq: usize,
    max_tokens: usize,
) -> (Vec<u32>, usize) {
    let mut out = Vec::new();
    let mut buffer: Vec<u32> = Vec::new();
    let mut tokens_seen = 0usize;
    let mut stories_consumed = 0usize;

    'outer: for ids in story_ids {
        stories_consumed += 1;
        buffer.extend(ids);
        while buffer.len() >= max_seq {
            let chunk: Vec<u32> = buffer.drain(..max_seq).collect();
            tokens_seen += chunk.len();
            if tokens_seen > max_tokens {
                break 'outer;
            }
            out.extend_from_slice(&chunk);
        }
    }
    (out, stories_consumed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drains_exact_multiple_chunks() {
        let (out, consumed) = chunk_budget(vec![vec![1, 2, 3], vec![4, 5, 6]].into_iter(), 3, 6);
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(consumed, 2);
    }

    #[test]
    fn stops_before_exceeding_budget_discarding_overshoot() {
        let (out, consumed) = chunk_budget(vec![vec![1, 2, 3], vec![4, 5, 6]].into_iter(), 3, 3);
        assert_eq!(out, vec![1, 2, 3]);
        assert_eq!(consumed, 2);
    }

    #[test]
    fn leftover_buffer_below_max_seq_is_never_emitted() {
        let (out, consumed) = chunk_budget(vec![vec![1, 2]].into_iter(), 3, 100);
        assert_eq!(out, Vec::<u32>::new());
        assert_eq!(consumed, 1);
    }

    #[test]
    fn multiple_chunks_drained_from_one_long_story() {
        let (out, consumed) = chunk_budget(vec![vec![1, 2, 3, 4, 5, 6]].into_iter(), 3, 100);
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(consumed, 1);
    }

    #[test]
    fn empty_input_yields_nothing() {
        let (out, consumed) = chunk_budget(std::iter::empty(), 3, 100);
        assert!(out.is_empty());
        assert_eq!(consumed, 0);
    }
}
