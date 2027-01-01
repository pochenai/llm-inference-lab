//! Explicit subset of the OpenAI Responses API consumed by codex-cli 0.177.3.
//!
//! The accepted request shape was captured from the pinned client (see
//! `tools/capture_codex.py` and `rust/docs/w16.md`). Anything outside this
//! subset is rejected with a named error instead of being silently ignored.

use serde::Deserialize;
use serde_json::{Map, Value};

/// Transport-independent API error, rendered as an OpenAI-style error body.
#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub code: String,
    pub message: String,
    pub kind: String,
}

impl ApiError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            code: "invalid_request".into(),
            message: message.into(),
            kind: "invalid_request_error".into(),
        }
    }

    pub fn unsupported(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            code: "unsupported_option".into(),
            message: message.into(),
            kind: "invalid_request_error".into(),
        }
    }

    pub fn model_not_found(model: &str) -> Self {
        Self {
            status: 404,
            code: "model_not_found".into(),
            message: format!("model `{model}` is not served by this endpoint"),
            kind: "invalid_request_error".into(),
        }
    }

    pub fn overloaded(message: impl Into<String>) -> Self {
        Self {
            status: 429,
            code: "overloaded".into(),
            message: message.into(),
            kind: "server_error".into(),
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            code: "internal_error".into(),
            message: message.into(),
            kind: "server_error".into(),
        }
    }

    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "code": self.code,
            }
        })
    }
}

/// A function tool definition normalized for chat-template rendering.
#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Value,
}

impl ToolDef {
    /// HF-style `{"type":"function","function":{...}}` entry used by the
    /// Qwen3.5 chat template's `<tools>` block.
    pub fn to_template_json(&self) -> Value {
        let mut function = Map::new();
        function.insert("name".into(), Value::String(self.name.clone()));
        if let Some(description) = &self.description {
            function.insert("description".into(), Value::String(description.clone()));
        }
        function.insert("parameters".into(), self.parameters.clone());
        serde_json::json!({ "type": "function", "function": Value::Object(function) })
    }
}

/// Normalized input item after validation.
#[derive(Debug, Clone)]
pub enum InputItem {
    Message {
        role: String,
        text: String,
    },
    FunctionCall {
        name: String,
        arguments: String,
        call_id: String,
    },
    FunctionCallOutput {
        call_id: String,
        output: String,
    },
}

/// Validated request, independent of HTTP framing.
#[derive(Debug, Clone)]
pub struct ValidatedRequest {
    pub items: Vec<InputItem>,
    pub tools: Vec<ToolDef>,
    pub tool_choice: ToolChoice,
    pub instructions: Option<String>,
    pub max_output_tokens: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
}

/// Top-level fields accepted and mapped into the validated request.
const SUPPORTED_FIELDS: &[&str] = &[
    "model",
    "stream",
    "input",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "instructions",
    "max_output_tokens",
];

/// Top-level fields accepted but intentionally inert for this stateless,
/// greedy, non-reasoning server. Documented in rust/docs/w16.md.
const IGNORED_FIELDS: &[&str] = &[
    "reasoning",
    "store",
    "include",
    "prompt_cache_key",
    "client_metadata",
];

/// Known OpenAI options this server deliberately does not implement.
const UNSUPPORTED_FIELDS: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "previous_response_id",
    "truncation",
    "background",
    "text",
    "logprobs",
    "top_logprobs",
    "service_tier",
    "user",
    "metadata",
    "modalities",
    "audio",
    "prediction",
    "stream_options",
];

pub fn validate_request(body: &Value, served_model: &str) -> Result<ValidatedRequest, ApiError> {
    let obj = body
        .as_object()
        .ok_or_else(|| ApiError::invalid("request body must be a JSON object"))?;

    for key in obj.keys() {
        if SUPPORTED_FIELDS.contains(&key.as_str()) || IGNORED_FIELDS.contains(&key.as_str()) {
            continue;
        }
        if UNSUPPORTED_FIELDS.contains(&key.as_str()) {
            return Err(ApiError::unsupported(format!(
                "option `{key}` is not supported by this local Responses subset"
            )));
        }
        return Err(ApiError::unsupported(format!(
            "unknown request field `{key}`"
        )));
    }

    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid("`model` must be a string"))?;
    if model != served_model {
        return Err(ApiError::model_not_found(model));
    }

    if let Some(stream) = obj.get("stream") {
        if stream.as_bool() != Some(true) {
            return Err(ApiError::unsupported(
                "only `stream: true` (SSE) responses are supported",
            ));
        }
    }

    if let Some(store) = obj.get("store") {
        if store.as_bool() != Some(false) {
            return Err(ApiError::unsupported(
                "`store: true` is not supported; responses are stateless and full history must be resent",
            ));
        }
    }

    if let Some(include) = obj.get("include") {
        let entries = include
            .as_array()
            .ok_or_else(|| ApiError::invalid("`include` must be an array"))?;
        for entry in entries {
            if entry.as_str() != Some("reasoning.encrypted_content") {
                return Err(ApiError::unsupported(format!(
                    "`include` entry {entry} is not supported"
                )));
            }
        }
    }

    let instructions = match obj.get("instructions") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Null) | None => None,
        Some(_) => return Err(ApiError::invalid("`instructions` must be a string")),
    };

    let max_output_tokens = match obj.get("max_output_tokens") {
        Some(Value::Number(n)) => {
            let n = n
                .as_u64()
                .filter(|n| *n >= 1)
                .ok_or_else(|| ApiError::invalid("`max_output_tokens` must be a positive integer"))?;
            Some(usize::try_from(n).map_err(|_| ApiError::invalid("`max_output_tokens` too large"))?)
        }
        Some(Value::Null) | None => None,
        Some(_) => return Err(ApiError::invalid("`max_output_tokens` must be an integer")),
    };

    let tool_choice = match obj.get("tool_choice") {
        Some(Value::String(s)) if s == "auto" => ToolChoice::Auto,
        Some(Value::String(s)) if s == "none" => ToolChoice::None,
        Some(Value::Null) | None => ToolChoice::Auto,
        Some(other) => {
            return Err(ApiError::unsupported(format!(
                "`tool_choice` value {other} is not supported (use \"auto\" or \"none\")"
            )))
        }
    };

    if let Some(parallel) = obj.get("parallel_tool_calls") {
        if !parallel.is_boolean() {
            return Err(ApiError::invalid("`parallel_tool_calls` must be a boolean"));
        }
    }

    let tools = parse_tools(obj.get("tools"))?;
    let items = parse_input(obj.get("input"))?;

    Ok(ValidatedRequest {
        items,
        tools,
        tool_choice,
        instructions,
        max_output_tokens,
    })
}

fn parse_tools(value: Option<&Value>) -> Result<Vec<ToolDef>, ApiError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let array = value
        .as_array()
        .ok_or_else(|| ApiError::invalid("`tools` must be an array"))?;
    let mut tools = Vec::new();
    for tool in array {
        let obj = tool
            .as_object()
            .ok_or_else(|| ApiError::invalid("each tool must be an object"))?;
        match obj.get("type").and_then(Value::as_str) {
            Some("function") => tools.push(parse_function_tool(obj)?),
            Some("namespace") => {
                // Codex namespaces group plain function sub-tools; flatten them
                // so the model sees callable functions (documented adaptation).
                let sub = obj
                    .get("tools")
                    .and_then(Value::as_array)
                    .ok_or_else(|| ApiError::invalid("`namespace` tool must carry a `tools` array"))?;
                for sub_tool in sub {
                    let sub_obj = sub_tool
                        .as_object()
                        .ok_or_else(|| ApiError::invalid("namespace sub-tool must be an object"))?;
                    if sub_obj.get("type").and_then(Value::as_str) != Some("function") {
                        return Err(ApiError::unsupported(
                            "only `function` sub-tools inside a `namespace` tool are supported",
                        ));
                    }
                    tools.push(parse_function_tool(sub_obj)?);
                }
            }
            Some(other) => {
                return Err(ApiError::unsupported(format!(
                    "tool type `{other}` is not supported (only `function` and `namespace` of functions)"
                )))
            }
            None => return Err(ApiError::invalid("tool is missing `type`")),
        }
    }
    for (i, tool) in tools.iter().enumerate() {
        if tools[..i].iter().any(|t| t.name == tool.name) {
            return Err(ApiError::invalid(format!(
                "duplicate tool name `{}`",
                tool.name
            )));
        }
    }
    Ok(tools)
}

fn parse_function_tool(obj: &Map<String, Value>) -> Result<ToolDef, ApiError> {
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::invalid("function tool must have a non-empty `name`"))?;
    if obj.get("strict").and_then(Value::as_bool) == Some(true) {
        return Err(ApiError::unsupported(format!(
            "function tool `{name}` requests `strict: true` constrained decoding, which is not supported"
        )));
    }
    let description = match obj.get("description") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Null) | None => None,
        Some(_) => return Err(ApiError::invalid("tool `description` must be a string")),
    };
    let parameters = match obj.get("parameters") {
        Some(v) if v.is_object() => v.clone(),
        Some(Value::Null) | None => serde_json::json!({ "type": "object", "properties": {} }),
        Some(_) => return Err(ApiError::invalid("tool `parameters` must be a JSON object")),
    };
    Ok(ToolDef {
        name: name.to_string(),
        description,
        parameters,
    })
}

#[derive(Deserialize)]
struct ContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
}

fn parse_input(value: Option<&Value>) -> Result<Vec<InputItem>, ApiError> {
    let Some(value) = value else {
        return Err(ApiError::invalid("`input` is required"));
    };
    let array = value
        .as_array()
        .ok_or_else(|| ApiError::invalid("`input` must be an array of items"))?;
    if array.is_empty() {
        return Err(ApiError::invalid("`input` must not be empty"));
    }
    let mut items = Vec::new();
    for item in array {
        let obj = item
            .as_object()
            .ok_or_else(|| ApiError::invalid("each input item must be an object"))?;
        match obj.get("type").and_then(Value::as_str) {
            Some("message") => {
                let role = obj
                    .get("role")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ApiError::invalid("message item must have a `role`"))?;
                if !matches!(role, "system" | "developer" | "user" | "assistant") {
                    return Err(ApiError::unsupported(format!(
                        "message role `{role}` is not supported"
                    )));
                }
                let text = extract_text(obj.get("content"), role)?;
                items.push(InputItem::Message {
                    role: role.to_string(),
                    text,
                });
            }
            Some("function_call") => {
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ApiError::invalid("function_call must have a `name`"))?;
                let arguments = obj
                    .get("arguments")
                    .and_then(Value::as_str)
                    .ok_or_else(|| ApiError::invalid("function_call must have string `arguments`"))?;
                serde_json::from_str::<Value>(arguments).map_err(|_| {
                    ApiError::invalid(format!(
                        "function_call `{name}` arguments are not valid JSON"
                    ))
                })?;
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ApiError::invalid("function_call must have a `call_id`"))?;
                items.push(InputItem::FunctionCall {
                    name: name.to_string(),
                    arguments: arguments.to_string(),
                    call_id: call_id.to_string(),
                });
            }
            Some("function_call_output") => {
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| ApiError::invalid("function_call_output must have a `call_id`"))?;
                let output = match obj.get("output") {
                    Some(Value::String(s)) => s.clone(),
                    Some(_) => {
                        return Err(ApiError::invalid(
                            "function_call_output `output` must be a string",
                        ))
                    }
                    None => {
                        return Err(ApiError::invalid(
                            "function_call_output must have an `output`",
                        ))
                    }
                };
                items.push(InputItem::FunctionCallOutput {
                    call_id: call_id.to_string(),
                    output,
                });
            }
            Some(other) => {
                return Err(ApiError::unsupported(format!(
                    "input item type `{other}` is not supported"
                )))
            }
            None => return Err(ApiError::invalid("input item is missing `type`")),
        }
    }
    Ok(items)
}

fn extract_text(content: Option<&Value>, role: &str) -> Result<String, ApiError> {
    match content {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut texts = Vec::new();
            for part in parts {
                let part: ContentPart = serde_json::from_value(part.clone())
                    .map_err(|_| ApiError::invalid("malformed message content part"))?;
                let expected = if role == "assistant" {
                    "output_text"
                } else {
                    "input_text"
                };
                if part.kind != expected {
                    return Err(ApiError::unsupported(format!(
                        "content part type `{}` is not supported for role `{role}` (expected `{expected}`)",
                        part.kind
                    )));
                }
                texts.push(part.text.unwrap_or_default());
            }
            Ok(texts.join("\n"))
        }
        Some(Value::Null) | None => Ok(String::new()),
        Some(_) => Err(ApiError::invalid(
            "message `content` must be a string or an array of text parts",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn base_request() -> Value {
        json!({
            "model": "test-model",
            "stream": true,
            "input": [
                {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "hi"}]}
            ],
            "store": false,
            "reasoning": {"summary": "auto"},
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": "k",
            "client_metadata": {"a": "b"},
            "parallel_tool_calls": true,
            "tool_choice": "auto"
        })
    }

    #[test]
    fn accepts_captured_codex_shape() {
        let mut req = base_request();
        req["tools"] = json!([
            {"type": "function", "name": "exec_command", "description": "run",
             "strict": false, "parameters": {"type": "object", "properties": {}}},
            {"type": "namespace", "name": "message_user", "tools": [
                {"type": "function", "name": "request_user_input", "parameters": {}}
            ]}
        ]);
        let validated = validate_request(&req, "test-model").unwrap();
        assert_eq!(validated.tools.len(), 2);
        assert_eq!(validated.tools[1].name, "request_user_input");
        assert_eq!(validated.tool_choice, ToolChoice::Auto);
    }

    #[test]
    fn rejects_unknown_and_unsupported_fields() {
        let mut req = base_request();
        req["temperature"] = json!(0.7);
        let err = validate_request(&req, "test-model").unwrap_err();
        assert_eq!(err.status, 400);
        assert!(err.message.contains("temperature"));

        let mut req = base_request();
        req["mystery_field"] = json!(1);
        let err = validate_request(&req, "test-model").unwrap_err();
        assert!(err.message.contains("mystery_field"));
    }

    #[test]
    fn rejects_store_true_and_non_stream() {
        let mut req = base_request();
        req["store"] = json!(true);
        assert!(validate_request(&req, "test-model").is_err());
        let mut req = base_request();
        req["stream"] = json!(false);
        assert!(validate_request(&req, "test-model").is_err());
    }

    #[test]
    fn rejects_wrong_model_and_unsupported_tools() {
        let req = base_request();
        let err = validate_request(&req, "other-model").unwrap_err();
        assert_eq!(err.status, 404);

        let mut req = base_request();
        req["tools"] = json!([{"type": "web_search"}]);
        let err = validate_request(&req, "test-model").unwrap_err();
        assert!(err.message.contains("web_search"));

        let mut req = base_request();
        req["tools"] = json!([{"type": "function", "name": "f", "strict": true}]);
        assert!(validate_request(&req, "test-model").is_err());
    }

    #[test]
    fn parses_tool_continuation_items() {
        let mut req = base_request();
        req["input"] = json!([
            {"type": "message", "role": "user", "content": "do it"},
            {"type": "function_call", "name": "exec_command",
             "arguments": "{\"cmd\":\"echo hi\"}", "call_id": "call_0"},
            {"type": "function_call_output", "call_id": "call_0", "output": "hi\n"}
        ]);
        let validated = validate_request(&req, "test-model").unwrap();
        assert_eq!(validated.items.len(), 3);
        assert!(matches!(validated.items[1], InputItem::FunctionCall { .. }));
        assert!(matches!(validated.items[2], InputItem::FunctionCallOutput { .. }));
    }

    #[test]
    fn rejects_bad_arguments_and_item_types() {
        let mut req = base_request();
        req["input"] = json!([
            {"type": "function_call", "name": "f", "arguments": "not json", "call_id": "c"}
        ]);
        assert!(validate_request(&req, "test-model").is_err());

        let mut req = base_request();
        req["input"] = json!([{"type": "reasoning", "encrypted_content": "x"}]);
        let err = validate_request(&req, "test-model").unwrap_err();
        assert!(err.message.contains("reasoning"));
    }
}
