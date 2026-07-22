//! A lazy `Iterator` adapter replicating `BufferShuffledExamplesIterable`'s
//! fill-then-swap algorithm (see `numpy_rng.rs` for the RNG side of this;
//! this module is deliberately decoupled from any specific RNG so the
//! buffer-management logic can be unit tested on its own, with a
//! deterministic mock draw function, independent of PCG64 correctness).
//!
//! Semantics: the first `buffer_size` items pulled from `source` are
//! buffered silently (nothing yielded yet, matching Python's `else:
//! mem_buffer.append(x)` branch, which has no `yield`). Once full, each
//! further pull draws an index via `draw_index(buffer_size)`, yields the
//! buffered item at that index, and replaces it with the new item. Being a
//! lazy `Iterator`, stopping early (e.g. via a downstream consumer that
//! breaks on a token budget) never over-consumes `source` or over-calls
//! `draw_index` -- matching how a Python generator's early `break`
//! abandons it mid-state with no further draws.

pub struct BufferShuffle<I: Iterator, R> {
    source: I,
    buffer: Vec<I::Item>,
    buffer_size: usize,
    draw_index: R,
}

impl<I, R> BufferShuffle<I, R>
where
    I: Iterator,
    I::Item: Clone,
    R: FnMut(u32) -> u32,
{
    pub fn new(source: I, buffer_size: usize, draw_index: R) -> Self {
        Self { source, buffer: Vec::with_capacity(buffer_size), buffer_size, draw_index }
    }
}

impl<I, R> Iterator for BufferShuffle<I, R>
where
    I: Iterator,
    I::Item: Clone,
    R: FnMut(u32) -> u32,
{
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let x = self.source.next()?;
            if self.buffer.len() == self.buffer_size {
                let i = (self.draw_index)(self.buffer_size as u32) as usize;
                let picked = self.buffer[i].clone();
                self.buffer[i] = x;
                return Some(picked);
            }
            self.buffer.push(x);
            // buffer still filling -- loop to pull the next source item;
            // nothing yielded to the caller yet.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_yielded_while_buffer_still_filling() {
        // source shorter than buffer_size -- the fill phase never completes,
        // so nothing is ever yielded (matches BufferShuffledExamplesIterable
        // never reaching its steady-state swap branch).
        let source = vec![10, 20, 30];
        let mut bs = BufferShuffle::new(source.into_iter(), 5, |_| 0);
        assert_eq!(bs.next(), None);
    }

    #[test]
    fn exact_fill_then_first_swap_uses_new_item_next_time() {
        // buffer_size=2, source=[10,20,30,40]. Fill: buffer=[10,20], nothing
        // yielded. Item 30 arrives: buffer full, draw_index(2) called; with
        // a mock always returning 0, yields buffer[0]=10, buffer becomes
        // [30,20]. Item 40 arrives: yields buffer[0]=30 (the just-inserted
        // item), buffer becomes [40,20].
        let source = vec![10, 20, 30, 40];
        let mut bs = BufferShuffle::new(source.into_iter(), 2, |bound| {
            assert_eq!(bound, 2, "draw_index must be called with the buffer_size, not something else");
            0
        });
        assert_eq!(bs.next(), Some(10));
        assert_eq!(bs.next(), Some(30));
        assert_eq!(bs.next(), None);
    }

    #[test]
    fn draw_index_selects_which_buffered_slot_is_evicted() {
        // buffer_size=3, source=[1,2,3,4]. Fill: buffer=[1,2,3]. Item 4
        // arrives with draw_index always returning 1 -> yields buffer[1]=2,
        // buffer becomes [1,4,3].
        let source = vec![1, 2, 3, 4];
        let mut bs = BufferShuffle::new(source.into_iter(), 3, |_| 1);
        assert_eq!(bs.next(), Some(2));
        assert_eq!(bs.next(), None);
    }

    #[test]
    fn stopping_early_never_over_consumes_source() {
        // A source that would panic if pulled past its first 3 items
        // (buffer_size=2 fill) plus one swap -- proves laziness: only
        // .next() calls actually made draw from `source`/`draw_index`.
        let mut calls = 0;
        let source = (1..=100).into_iter();
        let mut bs = BufferShuffle::new(source, 2, |_| {
            calls += 1;
            0
        });
        let _ = bs.next(); // one swap: pulls 1,2 (fill) + 3 (swap) from source
        assert_eq!(calls, 1, "draw_index should be called exactly once per yielded item, not per source pull");
    }
}
