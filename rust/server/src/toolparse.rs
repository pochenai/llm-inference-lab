//! Incremental parser turning model text deltas into text segments and
//! Qwen3.5 XML tool calls. Tags may split across arbitrary delta boundaries.
//!
//! Malformed or unterminated tool-call blocks are surfaced as literal text,
//! never as fabricated protocol tool calls.

use serde_json::{Map, Value};

use crate::tags;

#[derive(Debug, Clone, PartialEq)]
pub enum Segment {
    Text(String),
    ToolCall {
        name: String,
        arguments: Map<String, Value>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Text,
    InCall,
}

#[derive(Debug)]
pub struct ToolCallParser {
    buffer: String,
    state: State,
}

impl Default for ToolCallParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCallParser {
    pub fn new() -> Self {
        Self {
            buffer: String::new(),
            state: State::Text,
        }
    }

    /// Consume one text delta; returns segments that are now complete.
    pub fn feed(&mut self, delta: &str) -> Vec<Segment> {
        self.buffer.push_str(delta);
        let mut segments = Vec::new();
        loop {
            match self.state {
                State::Text => {
                    let open = tags::tool_call_open();
                    if let Some(pos) = self.buffer.find(&open) {
                        if pos > 0 {
                            segments.push(Segment::Text(self.buffer[..pos].to_string()));
                        }
                        self.buffer.drain(..pos + open.len());
                        self.state = State::InCall;
                    } else {
                        let keep = partial_suffix_len(&self.buffer, &open);
                        let emit_len = self.buffer.len() - keep;
                        if emit_len > 0 {
                            segments.push(Segment::Text(self.buffer[..emit_len].to_string()));
                            self.buffer.drain(..emit_len);
                        }
                        break;
                    }
                }
                State::InCall => {
                    let close = tags::tool_call_close();
                    if let Some(pos) = self.buffer.find(&close) {
                        let block = self.buffer[..pos].to_string();
                        self.buffer.drain(..pos + close.len());
                        self.state = State::Text;
                        segments.extend(parse_call_block(&block));
                    } else {
                        // Everything stays buffered until the block completes.
                        break;
                    }
                }
            }
        }
        segments
    }

    /// Flush at end of generation. An unterminated tool-call block is returned
    /// as literal text (including its opening tag).
    pub fn finish(&mut self) -> Vec<Segment> {
        let mut segments = Vec::new();
        let rest = std::mem::take(&mut self.buffer);
        if !rest.is_empty() {
            let text = match self.state {
                State::Text => rest,
                State::InCall => format!("{}{rest}", tags::tool_call_open()),
            };
            segments.push(Segment::Text(text));
        }
        self.state = State::Text;
        segments
    }
}

/// Length of the longest suffix of `buffer` that is a proper prefix of `tag`.
fn partial_suffix_len(buffer: &str, tag: &str) -> usize {
    let max = buffer.len().min(tag.len() - 1);
    for keep in (1..=max).rev() {
        if tag.is_char_boundary(keep) && buffer.ends_with(&tag[..keep]) {
            return keep;
        }
    }
    0
}

/// Parse the interior of one tool-call block (one or more function blocks).
/// On any structural failure the whole block is returned as literal text.
fn parse_call_block(block: &str) -> Vec<Segment> {
    let raw = || {
        vec![Segment::Text(format!(
            "{}{block}{}",
            tags::tool_call_open(),
            tags::tool_call_close()
        ))]
    };
    let mut rest = block.trim();
    let mut calls = Vec::new();
    while !rest.is_empty() {
        let fn_prefix = format!("<{}=", tags::FUNCTION);
        let Some(after_prefix) = rest.strip_prefix(&fn_prefix) else {
            return raw();
        };
        let Some(name_end) = after_prefix.find('>') else {
            return raw();
        };
        let name = after_prefix[..name_end].trim();
        if name.is_empty() {
            return raw();
        }
        rest = after_prefix[name_end + 1..].trim_start();

        let mut arguments = Map::new();
        let param_prefix = format!("<{}=", tags::PARAMETER);
        while let Some(after_param) = rest.strip_prefix(&param_prefix) {
            let Some(key_end) = after_param.find('>') else {
                return raw();
            };
            let key = after_param[..key_end].trim();
            if key.is_empty() {
                return raw();
            }
            let value_part = &after_param[key_end + 1..];
            let value_part = value_part.strip_prefix('\n').unwrap_or(value_part);
            let p_close = tags::close(tags::PARAMETER);
            let Some(value_end) = value_part.find(&p_close) else {
                return raw();
            };
            let mut value = &value_part[..value_end];
            if let Some(stripped) = value.strip_suffix('\n') {
                value = stripped;
            }
            let parsed = serde_json::from_str::<Value>(value.trim())
                .unwrap_or_else(|_| Value::String(value.to_string()));
            arguments.insert(key.to_string(), parsed);
            rest = value_part[value_end + p_close.len()..].trim_start();
        }

        let f_close = tags::close(tags::FUNCTION);
        let Some(after_fn) = rest.strip_prefix(&f_close) else {
            return raw();
        };
        rest = after_fn.trim_start();
        calls.push(Segment::ToolCall {
            name: name.to_string(),
            arguments,
        });
    }
    if calls.is_empty() {
        return raw();
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call_text(name: &str, params: &[(&str, &str)]) -> String {
        let mut out = format!("{}\n{}\n", tags::tool_call_open(), tags::function_open(name));
        for (key, value) in params {
            out.push_str(&format!(
                "{}\n{value}\n{}\n",
                tags::parameter_open(key),
                tags::close(tags::PARAMETER)
            ));
        }
        out.push_str(&format!("{}\n{}", tags::close(tags::FUNCTION), tags::tool_call_close()));
        out
    }

    #[test]
    fn plain_text_passes_through() {
        let mut parser = ToolCallParser::new();
        let segments = parser.feed("hello world");
        assert_eq!(segments, vec![Segment::Text("hello world".into())]);
        assert!(parser.finish().is_empty());
    }

    #[test]
    fn parses_call_split_across_deltas() {
        let text = call_text("exec_command", &[("cmd", "echo hi")]);
        let mut parser = ToolCallParser::new();
        let mut segments = Vec::new();
        // Feed one byte at a time to exercise every split point.
        for ch in text.chars() {
            let mut buf = [0u8; 4];
            segments.extend(parser.feed(ch.encode_utf8(&mut buf)));
        }
        segments.extend(parser.finish());
        assert_eq!(
            segments,
            vec![Segment::ToolCall {
                name: "exec_command".into(),
                arguments: json!({"cmd": "echo hi"}).as_object().unwrap().clone(),
            }]
        );
    }

    #[test]
    fn text_before_between_and_after_calls() {
        let mut parser = ToolCallParser::new();
        let input = format!(
            "before {} mid {} after",
            call_text("f", &[("a", "1")]),
            call_text("g", &[])
        );
        let mut segments = parser.feed(&input);
        segments.extend(parser.finish());
        assert_eq!(segments.len(), 5);
        assert_eq!(segments[0], Segment::Text("before ".into()));
        assert!(matches!(segments[1], Segment::ToolCall { ref name, .. } if name == "f"));
        assert_eq!(segments[2], Segment::Text(" mid ".into()));
        assert!(matches!(segments[3], Segment::ToolCall { ref name, .. } if name == "g"));
        assert_eq!(segments[4], Segment::Text(" after".into()));
        if let Segment::ToolCall { arguments, .. } = &segments[1] {
            assert_eq!(arguments["a"], json!(1));
        }
    }

    #[test]
    fn holds_back_partial_open_tag() {
        let mut parser = ToolCallParser::new();
        let open = tags::tool_call_open();
        let segments = parser.feed(&format!("text{}", &open[..open.len() - 2]));
        assert_eq!(segments, vec![Segment::Text("text".into())]);
        let segments = parser.feed(&format!("{}{}", &open[open.len() - 2..], "x"));
        assert!(segments.is_empty());
        let segments = parser.finish();
        assert_eq!(
            segments,
            vec![Segment::Text(format!("{}x", tags::tool_call_open()))]
        );
    }

    #[test]
    fn malformed_block_becomes_literal_text() {
        let mut parser = ToolCallParser::new();
        let input = format!(
            "{}\nnot a function\n{}",
            tags::tool_call_open(),
            tags::tool_call_close()
        );
        let segments = parser.feed(&input);
        assert_eq!(segments, vec![Segment::Text(input)]);
    }

    #[test]
    fn unterminated_block_flushes_as_text() {
        let mut parser = ToolCallParser::new();
        let input = format!("{}\n{}", tags::tool_call_open(), tags::function_open("f"));
        let segments = parser.feed(&input);
        assert!(segments.is_empty());
        assert_eq!(parser.finish(), vec![Segment::Text(input)]);
    }

    #[test]
    fn parses_json_and_multiline_values() {
        let mut parser = ToolCallParser::new();
        let input = call_text(
            "f",
            &[
                ("obj", "{\"k\": [1, 2]}"),
                ("flag", "true"),
                ("multi", "line one\nline two"),
                ("plain", "hello"),
            ],
        );
        let mut segments = parser.feed(&input);
        segments.extend(parser.finish());
        assert_eq!(segments.len(), 1);
        if let Segment::ToolCall { arguments, .. } = &segments[0] {
            assert_eq!(arguments["obj"], json!({"k": [1, 2]}));
            assert_eq!(arguments["flag"], json!(true));
            assert_eq!(arguments["multi"], json!("line one\nline two"));
            assert_eq!(arguments["plain"], json!("hello"));
        } else {
            panic!("expected tool call");
        }
    }

    #[test]
    fn multiple_functions_in_one_block() {
        let mut parser = ToolCallParser::new();
        let input = format!(
            "{}\n{}\n{}\n{}\n{}\n{}",
            tags::tool_call_open(),
            tags::function_open("f"),
            tags::close(tags::FUNCTION),
            tags::function_open("g"),
            tags::close(tags::FUNCTION),
            tags::tool_call_close(),
        );
        let mut segments = parser.feed(&input);
        segments.extend(parser.finish());
        assert_eq!(segments.len(), 2);
    }
}
