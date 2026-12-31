//! Pure-`std` JSON parser and formatter for `trqroo-cli` and structured specs.

use crate::TrqrooError;
use std::collections::BTreeMap;

/// Dynamic JSON value representation using `BTreeMap` for deterministic key ordering.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number stored as `f64`.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic key order.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parse a JSON string into a [`JsonValue`].
    pub fn parse(input: &str) -> Result<Self, TrqrooError> {
        let mut parser = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        parser.skip_ws();
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(TrqrooError::JsonError(format!(
                "trailing characters at byte {}",
                parser.pos
            )));
        }
        Ok(val)
    }

    /// Serialize to compact JSON string.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, false, 0);
        out
    }

    /// Serialize to pretty-printed JSON string.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out, true, 0);
        out.push('\n');
        out
    }

    fn write_json(&self, out: &mut String, pretty: bool, indent: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(n) => {
                if n.is_finite() {
                    if *n == 0.0 {
                        out.push('0');
                    } else {
                        out.push_str(&format!("{n}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_escaped_str(s, out),
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    item.write_json(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push(']');
            }
            Self::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if pretty {
                        out.push('\n');
                        push_indent(out, indent + 2);
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    if pretty {
                        out.push(' ');
                    }
                    v.write_json(out, pretty, indent + 2);
                }
                if pretty {
                    out.push('\n');
                    push_indent(out, indent);
                }
                out.push('}');
            }
        }
    }

    /// Borrow as an object map if this value is [`JsonValue::Object`].
    pub fn as_object(&self) -> Result<&BTreeMap<String, JsonValue>, TrqrooError> {
        match self {
            Self::Object(m) => Ok(m),
            _ => Err(TrqrooError::JsonError("expected JSON object".to_string())),
        }
    }

    /// Borrow as a slice if this value is [`JsonValue::Array`].
    pub fn as_array(&self) -> Result<&[JsonValue], TrqrooError> {
        match self {
            Self::Array(a) => Ok(a),
            _ => Err(TrqrooError::JsonError("expected JSON array".to_string())),
        }
    }

    /// Extract as `f64` if this value is [`JsonValue::Number`].
    pub fn as_f64(&self) -> Result<f64, TrqrooError> {
        match self {
            Self::Number(x) => Ok(*x),
            _ => Err(TrqrooError::JsonError("expected JSON number".to_string())),
        }
    }

    /// Extract as `usize` if this value is a non-negative integer [`JsonValue::Number`].
    pub fn as_usize(&self) -> Result<usize, TrqrooError> {
        match self {
            Self::Number(x) if x.is_finite() && *x >= 0.0 && (*x - x.round()).abs() < 1e-9 => {
                Ok(x.round() as usize)
            }
            _ => Err(TrqrooError::JsonError(
                "expected non-negative integer JSON number".to_string(),
            )),
        }
    }

    /// Extract as `&str` if this value is [`JsonValue::String`].
    pub fn as_str(&self) -> Result<&str, TrqrooError> {
        match self {
            Self::String(s) => Ok(s),
            _ => Err(TrqrooError::JsonError("expected JSON string".to_string())),
        }
    }

    /// Extract as `bool` if this value is [`JsonValue::Bool`].
    pub fn as_bool(&self) -> Result<bool, TrqrooError> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err(TrqrooError::JsonError("expected JSON boolean".to_string())),
        }
    }
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push(' ');
    }
}

fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Result<u8, TrqrooError> {
        let b = self
            .bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| TrqrooError::JsonError("unexpected end of JSON".to_string()))?;
        self.pos += 1;
        Ok(b)
    }

    fn parse_value(&mut self) -> Result<JsonValue, TrqrooError> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_null(),
            Some(b't') | Some(b'f') => self.parse_bool(),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(TrqrooError::JsonError(format!(
                "unexpected byte '{}' at {}",
                c as char, self.pos
            ))),
            None => Err(TrqrooError::JsonError("unexpected end of JSON".to_string())),
        }
    }

    fn parse_null(&mut self) -> Result<JsonValue, TrqrooError> {
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(JsonValue::Null)
        } else {
            Err(TrqrooError::JsonError(format!(
                "invalid literal at {}",
                self.pos
            )))
        }
    }

    fn parse_bool(&mut self) -> Result<JsonValue, TrqrooError> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(JsonValue::Bool(true))
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(JsonValue::Bool(false))
        } else {
            Err(TrqrooError::JsonError(format!(
                "invalid boolean at {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, TrqrooError> {
        let quote = self.next_byte()?;
        if quote != b'"' {
            return Err(TrqrooError::JsonError("expected '\"'".to_string()));
        }
        let mut out = String::new();
        loop {
            let b = self.next_byte()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next_byte()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = char::from_u32(code).ok_or_else(|| {
                                TrqrooError::JsonError("invalid unicode escape".to_string())
                            })?;
                            out.push(ch);
                        }
                        other => {
                            return Err(TrqrooError::JsonError(format!(
                                "invalid escape \\{}",
                                other as char
                            )))
                        }
                    }
                }
                _ => {
                    // Decode UTF-8 sequence starting at self.pos - 1
                    let start = self.pos - 1;
                    let width = utf8_width(b);
                    let end = start + width;
                    if end > self.bytes.len() {
                        return Err(TrqrooError::JsonError("truncated UTF-8 string".to_string()));
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..end]).map_err(|_| {
                        TrqrooError::JsonError("invalid UTF-8 in string".to_string())
                    })?;
                    out.push_str(slice);
                    self.pos = end;
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, TrqrooError> {
        let mut val = 0u32;
        for _ in 0..4 {
            let b = self.next_byte()?;
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(TrqrooError::JsonError("invalid hex digit".to_string())),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, TrqrooError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| TrqrooError::JsonError("invalid UTF-8 in number".to_string()))?;
        let val: f64 = s
            .parse()
            .map_err(|_| TrqrooError::JsonError(format!("invalid number '{s}'")))?;
        if !val.is_finite() {
            return Err(TrqrooError::JsonError(
                "number outside finite f64 range".into(),
            ));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue, TrqrooError> {
        self.next_byte()?; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b']' => return Ok(JsonValue::Array(items)),
                other => {
                    return Err(TrqrooError::JsonError(format!(
                        "expected ',' or ']', got '{}'",
                        other as char
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, TrqrooError> {
        self.next_byte()?; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            let colon = self.next_byte()?;
            if colon != b':' {
                return Err(TrqrooError::JsonError(format!(
                    "expected ':', got '{}'",
                    colon as char
                )));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => return Ok(JsonValue::Object(map)),
                other => {
                    return Err(TrqrooError::JsonError(format!(
                        "expected ',' or '}}', got '{}'",
                        other as char
                    )))
                }
            }
        }
    }
}

fn utf8_width(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if (first & 0xE0) == 0xC0 {
        2
    } else if (first & 0xF0) == 0xE0 {
        3
    } else {
        4
    }
}
