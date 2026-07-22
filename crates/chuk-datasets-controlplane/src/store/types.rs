//! Row types shared by every backend. JSON-valued fields are carried as
//! canonical strings (JCS for hashed forms, plain JSON for envelopes) — the
//! store never re-serializes a hashed form.

#[derive(Debug, Clone, PartialEq)]
pub struct DatasetRow {
    pub id: String,
    pub name: String,
    pub class: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VersionRow {
    pub id: String,
    pub version_id: String,
    pub content_sha: String,
    pub provenance_json: String,
    pub derived_from: Option<String>,
    pub tokenizer_sha: Option<String>,
    pub lengths_sha: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ContentRow {
    pub content_sha: String,
    pub schema: String,
    pub manifest_jcs: String,
    pub envelope_json: String,
    pub verification: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocationRow {
    pub role: String,
    pub backend: String,
    pub uri: String,
    pub status: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AddLocationOutcome {
    Added,
    /// §4.5: exactly one live canonical location per content.
    CanonicalConflict,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlanRow {
    pub plan_sha: String,
    pub params_jcs: String,
    pub dataset_sha: String,
    pub algorithm: String,
    pub planset_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlansetRow {
    pub id: String,
    pub name: String,
    /// The factorial spec (base params + seeds), as JSON.
    pub spec_json: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CollectionRow {
    pub collection_sha: String,
    pub name: Option<String>,
    pub members_jcs: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CollectionMemberRow {
    pub idx: i64,
    pub role: String,
    pub dataset_sha: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ApiKeyRow {
    pub id: String,
    pub name: String,
    pub key_sha256: String,
    /// `read | write | admin`; stored as a JSON array string.
    pub scopes: Vec<String>,
    pub created_by: String,
}

/// Verification tiers, highest first; upserts upgrade but never downgrade.
pub const VERIFICATION_TIERS: &[&str] = &["verified-2run", "verified-sampled", "single-dump"];

pub fn verification_rank(tier: &str) -> usize {
    VERIFICATION_TIERS.iter().position(|t| *t == tier).unwrap_or(VERIFICATION_TIERS.len())
}

/// The stronger (lower-rank) of two tiers — the ON CONFLICT rule in both backends.
pub fn stronger_verification<'a>(a: &'a str, b: &'a str) -> &'a str {
    if verification_rank(a) <= verification_rank(b) {
        a
    } else {
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_ordering() {
        assert_eq!(stronger_verification("verified-2run", "single-dump"), "verified-2run");
        assert_eq!(stronger_verification("single-dump", "verified-sampled"), "verified-sampled");
        assert_eq!(stronger_verification("single-dump", "single-dump"), "single-dump");
        // Unknown tiers always lose to known ones.
        assert_eq!(stronger_verification("bogus", "single-dump"), "single-dump");
    }
}
