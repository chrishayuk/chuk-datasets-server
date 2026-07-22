//! Pure token-budget chunking logic, decoupled from the tokenizer and file
//! I/O so it can be unit tested directly with small, hand-checkable inputs
//! instead of only exercised indirectly through the full pipeline.

/// Feeds pre-tokenized (BOS-prefixed, already truncated) story token-id
/// sequences through a running buffer, draining `max_seq`-sized chunks and
/// stopping once a chunk would push the total past `max_tokens` -- the
/// overshooting chunk and any leftover buffer are discarded, matching the
/// legacy `a0_dump_stream.py` behavior this recipe is patterned on.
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

pub fn urlencode_path(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drains_exact_multiple_chunks() {
        // 2 stories of 3 tokens each, max_seq=3 -> exactly 2 chunks, budget=6.
        let (out, consumed) = chunk_budget(vec![vec![1, 2, 3], vec![4, 5, 6]].into_iter(), 3, 6);
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(consumed, 2);
    }

    #[test]
    fn stops_before_exceeding_budget_discarding_overshoot() {
        // budget=3 (one chunk); a second full chunk would exceed it and is
        // discarded entirely -- but the story that produced it was still
        // pulled from the source, so it still counts as consumed.
        let (out, consumed) = chunk_budget(vec![vec![1, 2, 3], vec![4, 5, 6]].into_iter(), 3, 3);
        assert_eq!(out, vec![1, 2, 3]);
        assert_eq!(consumed, 2);
    }

    #[test]
    fn leftover_buffer_below_max_seq_is_never_emitted() {
        // only 2 tokens, never reaches max_seq=3 alone -- nothing dumped.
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

    #[test]
    fn urlencode_path_escapes_reserved_and_keeps_unreserved() {
        assert_eq!(urlencode_path("tiny-model/v11-pretrain-phase1"), "tiny-model%2Fv11-pretrain-phase1");
        assert_eq!(urlencode_path("a_b.c~d-9Z"), "a_b.c~d-9Z");
    }
}
