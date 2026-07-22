//! Sortable ids in the rig-wide format: `PREFIX-YYYYMMDD-HHMMSS-NNNNN`
//! (the format shared by the train and experiments servers). The sequence
//! component is an in-process counter — uniqueness within a second per
//! process, which matches how the siblings use it for row ids; content
//! identity never rides on these.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static SEQ: AtomicU64 = AtomicU64::new(1);

pub fn sortable_id(prefix: &str) -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed) % 100_000;
    format!("{prefix}-{}-{seq:05}", format_utc(secs))
}

/// `YYYYMMDD-HHMMSS` for a unix timestamp (proleptic Gregorian, UTC).
fn format_utc(secs: u64) -> String {
    let days = secs / 86_400;
    let (y, m, d) = civil_from_days(days as i64);
    let tod = secs % 86_400;
    format!(
        "{y:04}{m:02}{d:02}-{:02}{:02}{:02}",
        tod / 3600,
        (tod % 3600) / 60,
        tod % 60
    )
}

/// Howard Hinnant's `civil_from_days`: days since 1970-01-01 → (y, m, d).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_and_known_dates() {
        assert_eq!(format_utc(0), "19700101-000000");
        // 2026-07-22 12:34:56 UTC.
        assert_eq!(format_utc(1_784_723_696), "20260722-123456");
    }

    #[test]
    fn ids_are_unique_and_shaped() {
        let a = sortable_id("DS");
        let b = sortable_id("DS");
        assert_ne!(a, b);
        assert!(a.starts_with("DS-"));
        assert_eq!(a.len(), "DS-YYYYMMDD-HHMMSS-NNNNN".len());
    }

    #[test]
    fn leap_year_handling() {
        // 2024-02-29 00:00:00 UTC = 1709164800.
        assert_eq!(format_utc(1_709_164_800), "20240229-000000");
    }
}
