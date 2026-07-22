//! Distributed sharding of a planned epoch, chuk-mlx `BatchPlan.shard`
//! semantics: worker `rank` of `world_size` takes batches where
//! `i % world_size == rank` over the flat emission-order list. Sharding is
//! a *view* of the plan, never a reshuffle — the invariant the determinism
//! suite checks is that the ordered union of all ranks equals the full plan.

pub fn shard_batches<T: Clone>(batches: &[T], rank: u64, world_size: u64) -> Vec<T> {
    assert!(world_size > 0 && rank < world_size, "rank {rank} of {world_size}");
    batches
        .iter()
        .enumerate()
        .filter(|(i, _)| *i as u64 % world_size == rank)
        .map(|(_, b)| b.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_robin_assignment() {
        let batches: Vec<u32> = (0..7).collect();
        assert_eq!(shard_batches(&batches, 0, 3), vec![0, 3, 6]);
        assert_eq!(shard_batches(&batches, 1, 3), vec![1, 4]);
        assert_eq!(shard_batches(&batches, 2, 3), vec![2, 5]);
        assert_eq!(shard_batches(&batches, 0, 1), batches);
    }

    #[test]
    #[should_panic]
    fn rank_out_of_range_panics() {
        shard_batches(&[1, 2, 3], 3, 3);
    }
}
