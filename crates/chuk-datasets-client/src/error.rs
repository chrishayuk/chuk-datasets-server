#[derive(Debug, thiserror::Error)]
pub enum ClientError {
    /// The structural refusal (P1): bytes did not hash to their claimed
    /// identity. Never downgraded to a warning.
    #[error("sha256 mismatch from {origin}: expected {expected}, got {got} — refusing (P1)")]
    ShaMismatch { expected: String, got: String, origin: String },
    #[error("bad reference: {0}")]
    BadRef(String),
    #[error("resolve failed ({status}): {body}")]
    Resolve { status: u16, body: String },
    #[error("no fetchable location for {sha}: {reason}")]
    NoFetchableLocation { sha: String, reason: String },
    #[error("http error: {0}")]
    Http(String),
    #[error("io error: {0}")]
    Io(String),
    #[error("malformed server response: {0}")]
    Malformed(String),
}
