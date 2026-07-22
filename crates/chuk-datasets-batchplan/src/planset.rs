//! PlanSet expansion (spec §4.3): a factorial over seeds expands into member
//! plans, so a sweep like PE-0 is one catalog object with N resolvable plan
//! shas. Members differ only in `seed`; everything else is the base params.

use chuk_datasets_core::{IdentityError, PlanParams};

/// Expand a base plan across seeds. Returns `(params, plan_sha)` per member,
/// in seed order. Fails if the base params are invalid (§4.0 house rules).
pub fn expand_seeds(
    base: &PlanParams,
    seeds: &[u64],
) -> Result<Vec<(PlanParams, String)>, IdentityError> {
    let mut members = Vec::with_capacity(seeds.len());
    for seed in seeds {
        let mut params = base.clone();
        params.seed = seed.to_string();
        let sha = params.plan_sha()?;
        members.push((params, sha));
    }
    Ok(members)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chuk_datasets_core::PLAN_PARAMS_SCHEMA;

    fn base() -> PlanParams {
        PlanParams {
            schema: PLAN_PARAMS_SCHEMA.into(),
            dataset: hex::encode([1u8; 32]),
            tokenizer: hex::encode([2u8; 32]),
            algorithm: crate::TOKEN_BUDGET_ALGORITHM_ID.into(),
            seed: "0".into(),
            params: serde_json::json!({ "token_budget": 4096, "drop_last": true }),
        }
    }

    #[test]
    fn expands_in_seed_order_with_distinct_shas() {
        let members = expand_seeds(&base(), &[0, 1, 2]).unwrap();
        assert_eq!(members.len(), 3);
        assert_eq!(members[0].0.seed, "0");
        assert_eq!(members[2].0.seed, "2");
        let shas: std::collections::HashSet<_> =
            members.iter().map(|(_, sha)| sha.clone()).collect();
        assert_eq!(shas.len(), 3, "each seed is a distinct plan identity");
        // Member 0 with base seed "0" is identical to hashing the base itself.
        assert_eq!(members[0].1, base().plan_sha().unwrap());
    }

    #[test]
    fn invalid_base_fails_closed() {
        let mut bad = base();
        bad.dataset = "not-a-sha".into();
        assert!(expand_seeds(&bad, &[0]).is_err());
    }
}
