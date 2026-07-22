//! RFC 8785 (JCS) canonicalization, restricted to the house rules of spec §4.0:
//! no floats, no nulls, no integers outside the float-exact range — anything
//! that could exceed 2^53−1 must already be a decimal string. Violations are
//! hard errors, never coerced: identity must not shift under unchanged content.

use serde_json::Value;

/// Largest integer exactly representable as an IEEE-754 double (2^53 − 1).
pub const MAX_SAFE_INT: u64 = 9_007_199_254_740_991;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum CanonError {
    #[error("floats are not permitted in hashed objects (spec §4.0)")]
    Float,
    #[error("integer {0} exceeds 2^53-1; encode it as a decimal string (spec §4.0)")]
    IntTooLarge(String),
    #[error("null is not permitted in hashed objects; omit the field instead")]
    Null,
}

/// Serialize a value to its RFC 8785 canonical form under the §4.0 house rules.
pub fn to_jcs(value: &Value) -> Result<String, CanonError> {
    let mut out = String::new();
    write_value(value, &mut out)?;
    Ok(out)
}

fn write_value(value: &Value, out: &mut String) -> Result<(), CanonError> {
    match value {
        Value::Null => Err(CanonError::Null),
        Value::Bool(b) => {
            out.push_str(if *b { "true" } else { "false" });
            Ok(())
        }
        Value::Number(n) => {
            if n.is_f64() {
                return Err(CanonError::Float);
            }
            if let Some(u) = n.as_u64() {
                if u > MAX_SAFE_INT {
                    return Err(CanonError::IntTooLarge(u.to_string()));
                }
            } else if let Some(i) = n.as_i64() {
                if i.unsigned_abs() > MAX_SAFE_INT {
                    return Err(CanonError::IntTooLarge(i.to_string()));
                }
            }
            out.push_str(&n.to_string());
            Ok(())
        }
        Value::String(s) => {
            write_string(s, out);
            Ok(())
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out)?;
            }
            out.push(']');
            Ok(())
        }
        Value::Object(map) => {
            // RFC 8785 §3.2.3: sort property names by their UTF-16 code units.
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_by(|a, b| {
                let au: Vec<u16> = a.encode_utf16().collect();
                let bu: Vec<u16> = b.encode_utf16().collect();
                au.cmp(&bu)
            });
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(key, out);
                out.push(':');
                write_value(&map[key.as_str()], out)?;
            }
            out.push('}');
            Ok(())
        }
    }
}

/// RFC 8785 §3.2.2.2 string serialization (ECMAScript JSON.stringify rules):
/// escape `"` and `\`, use the two-character escapes for \b \t \n \f \r,
/// \u00xx (lowercase hex) for remaining controls, everything else literal UTF-8.
fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{000C}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sorts_keys_and_strips_whitespace() {
        let v = json!({"b": 1, "a": [2, true, "x"]});
        assert_eq!(to_jcs(&v).unwrap(), r#"{"a":[2,true,"x"],"b":1}"#);
    }

    #[test]
    fn rejects_floats() {
        assert_eq!(to_jcs(&json!({"x": 1.5})), Err(CanonError::Float));
    }

    #[test]
    fn rejects_null() {
        assert_eq!(to_jcs(&json!({"x": null})), Err(CanonError::Null));
    }

    #[test]
    fn rejects_unsafe_integers() {
        let v = json!({"seed": 9_007_199_254_740_992u64});
        assert!(matches!(to_jcs(&v), Err(CanonError::IntTooLarge(_))));
        // The boundary value itself is allowed.
        let v = json!({"n": MAX_SAFE_INT});
        assert_eq!(to_jcs(&v).unwrap(), format!(r#"{{"n":{}}}"#, MAX_SAFE_INT));
    }

    #[test]
    fn escapes_strings_per_rfc8785() {
        let v = json!({"s": "a\"b\\c\n\t\u{0001}€"});
        assert_eq!(to_jcs(&v).unwrap(), "{\"s\":\"a\\\"b\\\\c\\n\\t\\u0001€\"}");
    }

    #[test]
    fn utf16_key_ordering() {
        // From RFC 8785 appendix: keys sort by UTF-16 code units, so "\u{20ac}"
        // (euro, BMP) sorts before "\u{1f600}" (emoji, surrogate pair starts 0xd83d).
        let v = json!({"\u{1f600}": 1, "\u{20ac}": 2});
        let s = to_jcs(&v).unwrap();
        assert!(s.find('\u{20ac}').unwrap() < s.find('\u{1f600}').unwrap());
    }
}
