//! Zero-dependency, zero-panic RFC 8259 JSON parser and serializer.
//!
//! Used across `basal-capi`, `basal-wasm`, and `basal-cli` (CLI, HTTP server, MCP, hooks).

use crate::error::{BasalError, Result};

const MAX_DEPTH: usize = 64;

/// Dynamic JSON value supporting full UTF-8 strings, numbers, booleans, arrays, and objects.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_f64().map(|n| n as i64)
    }

    pub fn as_u64(&self) -> Option<u64> {
        self.as_f64().and_then(|n| {
            if n >= 0.0 {
                Some(n as u64)
            } else {
                None
            }
        })
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            Self::Object(pairs) => Some(pairs.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(pairs) => pairs.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Serializes this value into compact valid JSON.
    pub fn to_json_string(&self) -> String {
        let mut out = String::with_capacity(128);
        self.write_to(&mut out);
        out
    }

    pub fn write_to(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(true) => out.push_str("true"),
            Self::Bool(false) => out.push_str("false"),
            Self::Number(n) => {
                if n.is_finite() {
                    write_f64_compact(*n, out);
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_json_str(s, out),
            Self::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            Self::Object(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(k, out);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

fn push_u64_dec(mut n: u64, out: &mut String) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0_u8; 20];
    let mut len = 0_usize;
    while n > 0 {
        buf[len] = b'0' + (n % 10) as u8;
        n /= 10;
        len += 1;
    }
    for i in (0..len).rev() {
        out.push(buf[i] as char);
    }
}

/// Compact finite `f64` formatter avoiding stdlib Dragonbox tables in WASM builds.
fn write_f64_compact(n: f64, out: &mut String) {
    if n == 0.0 {
        out.push('0');
        return;
    }
    let mut v = n;
    if v < 0.0 {
        out.push('-');
        v = -v;
    }
    if v < 9_007_199_254_740_992.0 && v.fract() == 0.0 {
        push_u64_dec(v as u64, out);
        return;
    }
    if (1e-4..1e12).contains(&v) {
        let scaled = (v * 1_000_000.0).round() as u64;
        let int_part = scaled / 1_000_000;
        let mut frac_part = scaled % 1_000_000;
        push_u64_dec(int_part, out);
        if frac_part > 0 {
            out.push('.');
            let mut digits = [b'0'; 6];
            for d in digits.iter_mut().rev() {
                *d = b'0' + (frac_part % 10) as u8;
                frac_part /= 10;
            }
            let mut end = 6;
            while end > 1 && digits[end - 1] == b'0' {
                end -= 1;
            }
            for &b in &digits[..end] {
                out.push(b as char);
            }
        }
        return;
    }
    // Scientific fallback for very small/large numbers.
    let exp = v.log10().floor() as i32;
    let mant = v / 10.0_f64.powi(exp);
    write_f64_compact(mant, out);
    out.push('e');
    if exp < 0 {
        out.push('-');
        push_u64_dec(exp.unsigned_abs() as u64, out);
    } else {
        push_u64_dec(exp as u64, out);
    }
}

/// Escapes and quotes a UTF-8 string into `out`.
pub fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let v = c as u32;
                out.push_str("\\u00");
                out.push(HEX[((v >> 4) & 0xf) as usize] as char);
                out.push(HEX[(v & 0xf) as usize] as char);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parses a UTF-8 JSON document into a `JsonValue`.
pub fn parse_json(input: &str) -> Result<JsonValue> {
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(BasalError::Json(format!(
            "trailing characters at byte {}",
            parser.pos
        )));
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue> {
        if depth > MAX_DEPTH {
            return Err(BasalError::Json("maximum JSON nesting depth exceeded".into()));
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| BasalError::Json("unexpected end of JSON input".into()))?;
        match b {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(BasalError::Json(format!(
                "unexpected byte 0x{b:02x} at position {}",
                self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(BasalError::Json(format!(
                "invalid literal at position {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(BasalError::Json(format!(
                "expected '\"' at position {}",
                self.pos
            )));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| BasalError::Json("unterminated escape sequence".into()))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xd800..=0xdbff).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(BasalError::Json(
                                    "unpaired high UTF-16 surrogate".into(),
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xdc00..=0xdfff).contains(&low) {
                                return Err(BasalError::Json(
                                    "invalid low UTF-16 surrogate".into(),
                                ));
                            }
                            let cp = 0x10000
                                + ((u32::from(code) - 0xd800) << 10)
                                + (u32::from(low) - 0xdc00);
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| BasalError::Json("invalid unicode scalar".into()))?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| BasalError::Json("invalid unicode scalar".into()))?;
                            out.push(ch);
                        }
                    }
                    _ => {
                        return Err(BasalError::Json(format!(
                            "invalid escape '\\{}' at position {}",
                            esc as char, self.pos
                        )));
                    }
                }
            } else if b < 0x20 {
                return Err(BasalError::Json(format!(
                    "unescaped control character at position {}",
                    self.pos
                )));
            } else {
                // Copy maximal UTF-8 run directly.
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c == b'"' || c == b'\\' || c < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| BasalError::Json(format!("invalid UTF-8: {e}")))?;
                out.push_str(slice);
            }
        }
        Err(BasalError::Json("unterminated string literal".into()))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| BasalError::Json("truncated \\uXXXX escape".into()))?;
        self.pos += 4;
        let mut val = 0_u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err(BasalError::Json("invalid hex digit in \\u escape".into())),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(BasalError::Json(format!(
                    "invalid number at position {}",
                    self.pos
                )));
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(BasalError::Json(format!(
                    "missing fractional digits at position {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(BasalError::Json(format!(
                    "missing exponent digits at position {}",
                    self.pos
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| BasalError::Json(format!("number UTF-8 error: {e}")))?;
        let n = parse_f64_fast(s)
            .ok_or_else(|| BasalError::Json(format!("number parse error '{s}'")))?;
        if !n.is_finite() {
            return Err(BasalError::Json("non-finite JSON number".into()));
        }
        Ok(JsonValue::Number(n))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue> {
        self.pos += 1; // skip '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(BasalError::Json(format!(
                        "expected ',' or ']' at position {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue> {
        self.pos += 1; // skip '{'
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(pairs));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(BasalError::Json(format!(
                    "expected ':' at position {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            pairs.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(pairs));
                }
                _ => {
                    return Err(BasalError::Json(format!(
                        "expected ',' or '}}' at position {}",
                        self.pos
                    )));
                }
            }
        }
    }
}

/// Lightweight JSON float parser avoiding stdlib `dec2flt` tables in WASM builds.
fn parse_f64_fast(s: &str) -> Option<f64> {
    let bytes = s.as_bytes();
    let mut i = 0_usize;
    let neg = if bytes.first() == Some(&b'-') {
        i += 1;
        true
    } else {
        false
    };
    let mut mant: f64 = 0.0;
    let mut frac_exp: i32 = 0;
    let mut digits = 0_usize;

    while let Some(&b) = bytes.get(i) {
        if b.is_ascii_digit() {
            mant = mant * 10.0 + f64::from(b - b'0');
            digits += 1;
            i += 1;
        } else {
            break;
        }
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        while let Some(&b) = bytes.get(i) {
            if b.is_ascii_digit() {
                if digits < 18 {
                    mant = mant * 10.0 + f64::from(b - b'0');
                    frac_exp -= 1;
                    digits += 1;
                }
                i += 1;
            } else {
                break;
            }
        }
    }
    if digits == 0 {
        return None;
    }
    let mut exp10: i32 = 0;
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        i += 1;
        let exp_neg = match bytes.get(i) {
            Some(b'-') => {
                i += 1;
                true
            }
            Some(b'+') => {
                i += 1;
                false
            }
            _ => false,
        };
        let mut exp_digits = 0_usize;
        while let Some(&b) = bytes.get(i) {
            if b.is_ascii_digit() {
                exp10 = exp10.saturating_mul(10).saturating_add(i32::from(b - b'0'));
                exp_digits += 1;
                i += 1;
            } else {
                break;
            }
        }
        if exp_digits == 0 {
            return None;
        }
        if exp_neg {
            exp10 = -exp10;
        }
    }
    if i != bytes.len() {
        return None;
    }
    let total_exp = exp10.saturating_add(frac_exp);
    let val = if total_exp == 0 {
        mant
    } else if total_exp > 0 {
        mant * 10.0_f64.powi(total_exp)
    } else {
        mant / 10.0_f64.powi(-total_exp)
    };
    Some(if neg { -val } else { val })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_unicode_and_surrogates() {
        let src = r#"{"ru":"Привет 🚀","esc":"a\nb\"c\\d","sur":"\uD83D\uDE80","n":-3.25,"arr":[true,false,null,42]}"#;
        let parsed = parse_json(src);
        assert!(parsed.is_ok());
        if let Ok(v) = parsed {
            assert_eq!(v.get("ru").and_then(JsonValue::as_str), Some("Привет 🚀"));
            assert_eq!(v.get("sur").and_then(JsonValue::as_str), Some("🚀"));
            assert_eq!(v.get("n").and_then(JsonValue::as_f64), Some(-3.25));
            let s = v.to_json_string();
            let reparsed = parse_json(&s);
            assert_eq!(reparsed.ok(), Some(v));
        }
    }
}
