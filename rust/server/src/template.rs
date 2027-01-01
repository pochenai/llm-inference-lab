//! ChatML rendering mirroring the Qwen3.5 `tokenizer_config.json` chat template
//! for the text-only, non-thinking (`enable_thinking = false`) subset used by
//! the local Responses adapter. Tool calls use the template's XML
//! function/parameter format (see `tags.rs`).

use serde_json::{Map, Value};

use crate::protocol::{ApiError, InputItem, ToolChoice, ToolDef, ValidatedRequest};
use crate::tags;

const TOOLS_HEADER: &str = "# Tools\n\nYou have access to the following functions:\n\n";

fn tools_rules() -> String {
    format!(
        concat!(
            "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n",
            "{call_open}\n{fn_open}\n{p1_open}\nvalue_1\n{p_close}\n",
            "{p2_open}\nThis is the value for the second parameter\nthat can span\nmultiple lines\n{p_close}\n",
            "{fn_close}\n{call_close}\n\n",
            "<IMPORTANT>\nReminder:\n",
            "- Function calls MUST follow the specified format: an inner {fn_open_ex}{fn_close_ex} block must be nested within {call_open}{call_close} XML tags\n",
            "- Required parameters MUST be specified\n",
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n",
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n",
            "</IMPORTANT>"
        ),
        call_open = tags::tool_call_open(),
        call_close = tags::tool_call_close(),
        fn_open = tags::function_open("example_function_name"),
        fn_close = tags::close(tags::FUNCTION),
        fn_open_ex = tags::function_open("..."),
        fn_close_ex = tags::close(tags::FUNCTION),
        p1_open = tags::parameter_open("example_parameter_1"),
        p2_open = tags::parameter_open("example_parameter_2"),
        p_close = tags::close(tags::PARAMETER),
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

impl ChatMessage {
    fn new(role: Role, content: String) -> Self {
        Self {
            role,
            content,
            tool_calls: Vec::new(),
        }
    }
}

/// Normalize validated Responses input items into chat-template messages.
///
/// - `instructions` and leading `developer`/`system` messages merge into one
///   leading system message; mid-history developer/system notices (Codex
///   command-session updates) render in place as user content.
/// - `function_call` items attach to the preceding assistant message (or open
///   an empty one); `function_call_output` items become `tool` messages.
pub fn to_chat_messages(request: &ValidatedRequest) -> Result<Vec<ChatMessage>, ApiError> {
    let mut messages: Vec<ChatMessage> = Vec::new();
    if let Some(instructions) = &request.instructions {
        messages.push(ChatMessage::new(Role::System, instructions.clone()));
    }
    let mut seen_non_system = false;
    for item in &request.items {
        match item {
            InputItem::Message { role, text } => match role.as_str() {
                "system" | "developer" => {
                    if seen_non_system {
                        // Codex injects developer notices mid-history (e.g.
                        // `<command_sessions>` background-command updates). The
                        // Qwen template only allows a leading system turn, so
                        // render them in place as user content — the same
                        // convention Codex itself uses for environment context.
                        messages.push(ChatMessage::new(Role::User, text.clone()));
                        continue;
                    }
                    if let Some(first) = messages.first_mut() {
                        if first.role == Role::System {
                            if !first.content.is_empty() && !text.is_empty() {
                                first.content.push_str("\n\n");
                            }
                            first.content.push_str(text);
                            continue;
                        }
                    }
                    messages.push(ChatMessage::new(Role::System, text.clone()));
                }
                "user" => {
                    seen_non_system = true;
                    messages.push(ChatMessage::new(Role::User, text.clone()));
                }
                "assistant" => {
                    seen_non_system = true;
                    messages.push(ChatMessage::new(Role::Assistant, text.clone()));
                }
                other => {
                    return Err(ApiError::unsupported(format!(
                        "message role `{other}` is not supported"
                    )))
                }
            },
            InputItem::FunctionCall {
                name, arguments, ..
            } => {
                seen_non_system = true;
                let value: Value = serde_json::from_str(arguments).map_err(|_| {
                    ApiError::invalid(format!("function_call `{name}` arguments are not valid JSON"))
                })?;
                let Value::Object(arguments) = value else {
                    return Err(ApiError::invalid(format!(
                        "function_call `{name}` arguments must be a JSON object"
                    )));
                };
                let call = ToolCall {
                    name: name.clone(),
                    arguments,
                };
                match messages.last_mut() {
                    Some(last) if last.role == Role::Assistant => last.tool_calls.push(call),
                    _ => {
                        let mut message = ChatMessage::new(Role::Assistant, String::new());
                        message.tool_calls.push(call);
                        messages.push(message);
                    }
                }
            }
            InputItem::FunctionCallOutput { output, .. } => {
                seen_non_system = true;
                messages.push(ChatMessage::new(Role::Tool, output.clone()));
            }
        }
    }
    if !messages.iter().any(|m| m.role == Role::User) {
        return Err(ApiError::invalid(
            "input must contain at least one user message",
        ));
    }
    Ok(messages)
}

fn parameter_value_string(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn render_tool_call(call: &ToolCall, first: bool, content_non_empty: bool) -> String {
    let mut out = String::new();
    if first {
        if content_non_empty {
            out.push_str("\n\n");
        }
    } else {
        out.push('\n');
    }
    out.push_str(&tags::tool_call_open());
    out.push('\n');
    out.push_str(&tags::function_open(&call.name));
    out.push('\n');
    for (name, value) in &call.arguments {
        out.push_str(&tags::parameter_open(name));
        out.push('\n');
        out.push_str(&parameter_value_string(value));
        out.push('\n');
        out.push_str(&tags::close(tags::PARAMETER));
        out.push('\n');
    }
    out.push_str(&tags::close(tags::FUNCTION));
    out.push('\n');
    out.push_str(&tags::tool_call_close());
    out
}

/// Render the full prompt including the non-thinking assistant generation
/// prefix, mirroring the Qwen3.5 Jinja template's text-only path.
pub fn render_prompt(
    messages: &[ChatMessage],
    tools: &[ToolDef],
    tool_choice: ToolChoice,
) -> Result<String, ApiError> {
    let tools = if tool_choice == ToolChoice::None {
        &[][..]
    } else {
        tools
    };
    let mut out = String::new();
    let mut start = 0usize;

    if !tools.is_empty() {
        let mut system = String::from(TOOLS_HEADER);
        system.push_str(&tags::open("tools"));
        for tool in tools {
            system.push('\n');
            system.push_str(&serde_json::to_string(&tool.to_template_json()).unwrap_or_default());
        }
        system.push('\n');
        system.push_str(&tags::close("tools"));
        system.push_str(&tools_rules());
        if let Some(first) = messages.first() {
            if first.role == Role::System {
                let content = first.content.trim();
                if !content.is_empty() {
                    system.push_str("\n\n");
                    system.push_str(content);
                }
                start = 1;
            }
        }
        out.push_str(tags::IM_START);
        out.push_str("system\n");
        out.push_str(&system);
        out.push_str(tags::IM_END);
        out.push('\n');
    } else if let Some(first) = messages.first() {
        if first.role == Role::System {
            out.push_str(tags::IM_START);
            out.push_str("system\n");
            out.push_str(first.content.trim());
            out.push_str(tags::IM_END);
            out.push('\n');
            start = 1;
        }
    }

    // The template wraps assistant turns after the last real user query in an
    // empty think block; tool outputs are rendered as user tool_response turns
    // and do not count as queries.
    let last_query_index = messages
        .iter()
        .rposition(|m| m.role == Role::User)
        .ok_or_else(|| ApiError::invalid("input must contain at least one user message"))?;

    let mut prev_role: Option<Role> = None;
    for (index, message) in messages.iter().enumerate().skip(start) {
        let content = message.content.trim();
        match message.role {
            Role::System => {
                return Err(ApiError::invalid(
                    "system/developer messages must precede all other input items",
                ))
            }
            Role::User => {
                out.push_str(tags::IM_START);
                out.push_str("user\n");
                out.push_str(content);
                out.push_str(tags::IM_END);
                out.push('\n');
            }
            Role::Assistant => {
                out.push_str(tags::IM_START);
                out.push_str("assistant\n");
                if index > last_query_index {
                    out.push_str(&tags::think_open());
                    out.push_str("\n\n");
                    out.push_str(&tags::think_close());
                    out.push_str("\n\n");
                }
                out.push_str(content);
                for (call_index, call) in message.tool_calls.iter().enumerate() {
                    out.push_str(&render_tool_call(
                        call,
                        call_index == 0,
                        !content.is_empty(),
                    ));
                }
                out.push_str(tags::IM_END);
                out.push('\n');
            }
            Role::Tool => {
                if prev_role != Some(Role::Tool) {
                    out.push_str(tags::IM_START);
                    out.push_str("user");
                }
                out.push('\n');
                out.push_str(&tags::tool_response_open());
                out.push('\n');
                out.push_str(content);
                out.push('\n');
                out.push_str(&tags::tool_response_close());
                let next_is_tool = messages
                    .get(index + 1)
                    .is_some_and(|m| m.role == Role::Tool);
                if !next_is_tool {
                    out.push_str(tags::IM_END);
                    out.push('\n');
                }
            }
        }
        prev_role = Some(message.role);
    }

    out.push_str(&tags::generation_prefix());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::validate_request;
    use serde_json::json;

    fn validated(input: Value, tools: Value) -> ValidatedRequest {
        let req = json!({
            "model": "m",
            "stream": true,
            "input": input,
            "tools": tools,
        });
        validate_request(&req, "m").unwrap()
    }

    fn render(request: &ValidatedRequest) -> String {
        let messages = to_chat_messages(request).unwrap();
        render_prompt(&messages, &request.tools, request.tool_choice).unwrap()
    }

    #[test]
    fn renders_plain_chatml_with_generation_prefix() {
        let request = validated(
            json!([
                {"type": "message", "role": "developer", "content": "You are helpful."},
                {"type": "message", "role": "user", "content": "hi"}
            ]),
            json!(null),
        );
        let prompt = render(&request);
        assert_eq!(
            prompt,
            format!(
                "{start}system\nYou are helpful.{end}\n\
                 {start}user\nhi{end}\n\
                 {prefix}",
                start = tags::IM_START,
                end = tags::IM_END,
                prefix = tags::generation_prefix()
            )
        );
    }

    #[test]
    fn merges_leading_developer_messages_and_instructions() {
        let mut req = json!({
            "model": "m",
            "stream": true,
            "instructions": "I",
            "input": [
                {"type": "message", "role": "developer", "content": "A"},
                {"type": "message", "role": "developer", "content": "B"},
                {"type": "message", "role": "user", "content": "q"}
            ],
        });
        req["tools"] = json!(null);
        let request = validate_request(&req, "m").unwrap();
        let messages = to_chat_messages(&request).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "I\n\nA\n\nB");
    }

    #[test]
    fn renders_tools_and_call_continuation() {
        let request = validated(
            json!([
                {"type": "message", "role": "developer", "content": "sys"},
                {"type": "message", "role": "user", "content": "run echo"},
                {"type": "function_call", "name": "exec_command",
                 "arguments": "{\"cmd\": \"echo hi\", \"n\": 3}", "call_id": "call_0"},
                {"type": "function_call_output", "call_id": "call_0", "output": "hi\n"}
            ]),
            json!([{"type": "function", "name": "exec_command", "description": "run",
                    "parameters": {"type": "object"}}]),
        );
        let prompt = render(&request);
        assert!(prompt.starts_with(&format!("{}system\n# Tools\n", tags::IM_START)));
        assert!(prompt.contains(&format!("{}\n", tags::open("tools"))));
        assert!(prompt.contains("\"name\":\"exec_command\""));
        assert!(prompt.contains(&format!("\n\nsys{}\n", tags::IM_END)));
        let expected_call = format!(
            "{start}assistant\n{think}\n\n{think_close}\n\n\
             {call_open}\n{fn_open}\n{p_open}\necho hi\n{p_close}\n\
             {pn_open}\n3\n{p_close}\n{fn_close}\n{call_close}{end}\n",
            start = tags::IM_START,
            think = tags::think_open(),
            think_close = tags::think_close(),
            call_open = tags::tool_call_open(),
            fn_open = tags::function_open("exec_command"),
            p_open = tags::parameter_open("cmd"),
            pn_open = tags::parameter_open("n"),
            p_close = tags::close(tags::PARAMETER),
            fn_close = tags::close(tags::FUNCTION),
            call_close = tags::tool_call_close(),
            end = tags::IM_END,
        );
        assert!(prompt.contains(&expected_call), "prompt was:\n{prompt}");
        assert!(prompt.contains(&format!(
            "{start}user\n{tr_open}\nhi\n{tr_close}{end}\n",
            start = tags::IM_START,
            tr_open = tags::tool_response_open(),
            tr_close = tags::tool_response_close(),
            end = tags::IM_END,
        )));
        assert!(prompt.ends_with(&tags::generation_prefix()));
    }

    #[test]
    fn groups_consecutive_tool_outputs_into_one_user_turn() {
        let request = validated(
            json!([
                {"type": "message", "role": "user", "content": "q"},
                {"type": "function_call", "name": "f", "arguments": "{}", "call_id": "c1"},
                {"type": "function_call", "name": "g", "arguments": "{}", "call_id": "c2"},
                {"type": "function_call_output", "call_id": "c1", "output": "r1"},
                {"type": "function_call_output", "call_id": "c2", "output": "r2"}
            ]),
            json!(null),
        );
        let prompt = render(&request);
        let user_turns = prompt.matches(&format!("{}user", tags::IM_START)).count();
        assert_eq!(user_turns, 2);
        assert!(prompt.contains(&format!(
            "{tr_open}\nr1\n{tr_close}\n{tr_open}\nr2\n{tr_close}",
            tr_open = tags::tool_response_open(),
            tr_close = tags::tool_response_close(),
        )));
        let calls = prompt.matches(&tags::tool_call_open()).count();
        assert_eq!(calls, 2);
    }

    #[test]
    fn assistant_history_before_last_query_has_no_think_wrapper() {
        let request = validated(
            json!([
                {"type": "message", "role": "user", "content": "q1"},
                {"type": "message", "role": "assistant", "content": "a1"},
                {"type": "message", "role": "user", "content": "q2"}
            ]),
            json!(null),
        );
        let prompt = render(&request);
        assert!(prompt.contains(&format!(
            "{start}assistant\na1{end}\n",
            start = tags::IM_START,
            end = tags::IM_END
        )));
    }

    #[test]
    fn mid_history_developer_renders_as_user_turn() {
        let request = validated(
            json!([
                {"type": "message", "role": "developer", "content": "sys"},
                {"type": "message", "role": "user", "content": "q"},
                {"type": "message", "role": "assistant", "content": "a"},
                {"type": "message", "role": "developer",
                 "content": "<command_sessions>running 89350</command_sessions>"}
            ]),
            json!(null),
        );
        let messages = to_chat_messages(&request).unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[3].role, Role::User);
        let prompt = render(&request);
        assert!(prompt.contains(&format!(
            "{start}user\n<command_sessions>running 89350</command_sessions>{end}\n",
            start = tags::IM_START,
            end = tags::IM_END
        )));
    }

    #[test]
    fn rejects_missing_user() {
        let request = validated(
            json!([{"type": "message", "role": "assistant", "content": "a"}]),
            json!(null),
        );
        assert!(to_chat_messages(&request).is_err());
    }

    #[test]
    fn tool_choice_none_drops_tools_section() {
        let mut req = json!({
            "model": "m",
            "stream": true,
            "tool_choice": "none",
            "input": [{"type": "message", "role": "user", "content": "q"}],
            "tools": [{"type": "function", "name": "f"}],
        });
        req["tools"][0]["parameters"] = json!({});
        let request = validate_request(&req, "m").unwrap();
        let prompt = render(&request);
        assert!(!prompt.contains("# Tools"));
    }
}
