//! Transport-independent Responses API events.
//!
//! `ResponseEmitter` maps text/tool-call segments and terminal outcomes to
//! protocol events; the SSE writer (or any future transport) only frames them.
//! Unit tests consume the events in memory without HTTP.

use serde::Serialize;
use serde_json::{Map, Value};

use crate::toolparse::Segment;

#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "output_text")]
    OutputText {
        text: String,
        annotations: Vec<Value>,
    },
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub enum Item {
    #[serde(rename = "message")]
    Message {
        id: String,
        status: String,
        role: String,
        content: Vec<ContentPart>,
    },
    #[serde(rename = "function_call")]
    FunctionCall {
        id: String,
        status: String,
        call_id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct Response {
    pub id: String,
    pub object: String,
    pub created_at: u64,
    pub status: String,
    pub model: String,
    pub output: Vec<Item>,
    pub error: Option<Value>,
    pub incomplete_details: Option<Value>,
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub enum ApiEvent {
    #[serde(rename = "response.created")]
    Created { response: Response },
    #[serde(rename = "response.output_item.added")]
    OutputItemAdded { output_index: usize, item: Item },
    #[serde(rename = "response.content_part.added")]
    ContentPartAdded {
        item_id: String,
        output_index: usize,
        content_index: usize,
        part: ContentPart,
    },
    #[serde(rename = "response.output_text.delta")]
    TextDelta {
        item_id: String,
        output_index: usize,
        content_index: usize,
        delta: String,
    },
    #[serde(rename = "response.output_text.done")]
    TextDone {
        item_id: String,
        output_index: usize,
        content_index: usize,
        text: String,
    },
    #[serde(rename = "response.content_part.done")]
    ContentPartDone {
        item_id: String,
        output_index: usize,
        content_index: usize,
        part: ContentPart,
    },
    #[serde(rename = "response.output_item.done")]
    OutputItemDone { output_index: usize, item: Item },
    #[serde(rename = "response.function_call_arguments.delta")]
    FunctionArgsDelta {
        item_id: String,
        output_index: usize,
        delta: String,
    },
    #[serde(rename = "response.function_call_arguments.done")]
    FunctionArgsDone {
        item_id: String,
        output_index: usize,
        arguments: String,
    },
    #[serde(rename = "response.completed")]
    Completed { response: Response },
    #[serde(rename = "response.incomplete")]
    Incomplete { response: Response },
    #[serde(rename = "response.failed")]
    Failed { response: Response },
}

impl ApiEvent {
    pub fn event_name(&self) -> &'static str {
        match self {
            Self::Created { .. } => "response.created",
            Self::OutputItemAdded { .. } => "response.output_item.added",
            Self::ContentPartAdded { .. } => "response.content_part.added",
            Self::TextDelta { .. } => "response.output_text.delta",
            Self::TextDone { .. } => "response.output_text.done",
            Self::ContentPartDone { .. } => "response.content_part.done",
            Self::OutputItemDone { .. } => "response.output_item.done",
            Self::FunctionArgsDelta { .. } => "response.function_call_arguments.delta",
            Self::FunctionArgsDone { .. } => "response.function_call_arguments.done",
            Self::Completed { .. } => "response.completed",
            Self::Incomplete { .. } => "response.incomplete",
            Self::Failed { .. } => "response.failed",
        }
    }
}

struct OpenMessage {
    id: String,
    output_index: usize,
    text: String,
}

/// State machine producing correctly ordered events for one response.
pub struct ResponseEmitter {
    response: Response,
    open_message: Option<OpenMessage>,
    next_output_index: usize,
    item_counter: usize,
    terminal: bool,
}

impl ResponseEmitter {
    pub fn new(response_id: String, model: String, created_at: u64) -> Self {
        Self {
            response: Response {
                id: response_id,
                object: "response".into(),
                created_at,
                status: "in_progress".into(),
                model,
                output: Vec::new(),
                error: None,
                incomplete_details: None,
                usage: None,
            },
            open_message: None,
            next_output_index: 0,
            item_counter: 0,
            terminal: false,
        }
    }

    pub fn created(&self) -> ApiEvent {
        ApiEvent::Created {
            response: self.response.clone(),
        }
    }

    fn next_item_id(&mut self, prefix: &str) -> String {
        self.item_counter += 1;
        format!("{prefix}_{}_{}", self.response.id, self.item_counter)
    }

    /// Consume one parsed segment from the generation stream.
    pub fn on_segment(&mut self, segment: Segment) -> Vec<ApiEvent> {
        match segment {
            Segment::Text(text) => self.on_text(&text),
            Segment::ToolCall { name, arguments } => self.on_tool_call(&name, &arguments),
        }
    }

    pub fn on_text(&mut self, delta: &str) -> Vec<ApiEvent> {
        if delta.is_empty() || self.terminal {
            return Vec::new();
        }
        let mut events = Vec::new();
        if self.open_message.is_none() {
            let id = self.next_item_id("msg");
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            events.push(ApiEvent::OutputItemAdded {
                output_index,
                item: Item::Message {
                    id: id.clone(),
                    status: "in_progress".into(),
                    role: "assistant".into(),
                    content: Vec::new(),
                },
            });
            events.push(ApiEvent::ContentPartAdded {
                item_id: id.clone(),
                output_index,
                content_index: 0,
                part: ContentPart::OutputText {
                    text: String::new(),
                    annotations: Vec::new(),
                },
            });
            self.open_message = Some(OpenMessage {
                id,
                output_index,
                text: String::new(),
            });
        }
        let open = self.open_message.as_mut().expect("opened above");
        open.text.push_str(delta);
        events.push(ApiEvent::TextDelta {
            item_id: open.id.clone(),
            output_index: open.output_index,
            content_index: 0,
            delta: delta.to_string(),
        });
        events
    }

    pub fn on_tool_call(&mut self, name: &str, arguments: &Map<String, Value>) -> Vec<ApiEvent> {
        if self.terminal {
            return Vec::new();
        }
        let mut events = self.close_message("completed");
        let id = self.next_item_id("fc");
        let call_id = format!("call_{}_{}", self.response.id, self.item_counter);
        let output_index = self.next_output_index;
        self.next_output_index += 1;
        let arguments = serde_json::to_string(arguments).unwrap_or_else(|_| "{}".into());
        events.push(ApiEvent::OutputItemAdded {
            output_index,
            item: Item::FunctionCall {
                id: id.clone(),
                status: "in_progress".into(),
                call_id: call_id.clone(),
                name: name.to_string(),
                arguments: String::new(),
            },
        });
        events.push(ApiEvent::FunctionArgsDelta {
            item_id: id.clone(),
            output_index,
            delta: arguments.clone(),
        });
        events.push(ApiEvent::FunctionArgsDone {
            item_id: id.clone(),
            output_index,
            arguments: arguments.clone(),
        });
        let item = Item::FunctionCall {
            id,
            status: "completed".into(),
            call_id,
            name: name.to_string(),
            arguments,
        };
        events.push(ApiEvent::OutputItemDone {
            output_index,
            item: item.clone(),
        });
        self.response.output.push(item);
        events
    }

    fn close_message(&mut self, status: &str) -> Vec<ApiEvent> {
        let Some(open) = self.open_message.take() else {
            return Vec::new();
        };
        let part = ContentPart::OutputText {
            text: open.text.clone(),
            annotations: Vec::new(),
        };
        let item = Item::Message {
            id: open.id.clone(),
            status: status.to_string(),
            role: "assistant".into(),
            content: vec![part.clone()],
        };
        let events = vec![
            ApiEvent::TextDone {
                item_id: open.id.clone(),
                output_index: open.output_index,
                content_index: 0,
                text: open.text,
            },
            ApiEvent::ContentPartDone {
                item_id: open.id.clone(),
                output_index: open.output_index,
                content_index: 0,
                part,
            },
            ApiEvent::OutputItemDone {
                output_index: open.output_index,
                item: item.clone(),
            },
        ];
        self.response.output.push(item);
        events
    }

    fn terminal_response(&mut self, status: &str, usage: Usage) -> Response {
        self.response.status = status.to_string();
        self.response.usage = Some(usage);
        self.response.clone()
    }

    pub fn finish_completed(&mut self, usage: Usage) -> Vec<ApiEvent> {
        if self.terminal {
            return Vec::new();
        }
        self.terminal = true;
        let mut events = self.close_message("completed");
        events.push(ApiEvent::Completed {
            response: self.terminal_response("completed", usage),
        });
        events
    }

    /// Generation stopped at the output-token budget without a natural end.
    pub fn finish_incomplete(&mut self, usage: Usage) -> Vec<ApiEvent> {
        if self.terminal {
            return Vec::new();
        }
        self.terminal = true;
        let mut events = self.close_message("completed");
        self.response.incomplete_details = Some(serde_json::json!({
            "reason": "max_output_tokens"
        }));
        events.push(ApiEvent::Incomplete {
            response: self.terminal_response("incomplete", usage),
        });
        events
    }

    /// Failed or cancelled generation; never reported as success.
    pub fn finish_failed(&mut self, code: &str, message: &str) -> Vec<ApiEvent> {
        if self.terminal {
            return Vec::new();
        }
        self.terminal = true;
        let mut events = self.close_message("incomplete");
        self.response.error = Some(serde_json::json!({
            "code": code,
            "message": message,
        }));
        events.push(ApiEvent::Failed {
            response: self.terminal_response("failed", Usage {
                input_tokens: 0,
                output_tokens: 0,
                total_tokens: 0,
            }),
        });
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn emitter() -> ResponseEmitter {
        ResponseEmitter::new("resp_test".into(), "m".into(), 0)
    }

    fn usage() -> Usage {
        Usage {
            input_tokens: 10,
            output_tokens: 3,
            total_tokens: 13,
        }
    }

    fn names(events: &[ApiEvent]) -> Vec<&'static str> {
        events.iter().map(ApiEvent::event_name).collect()
    }

    #[test]
    fn text_only_event_ordering() {
        let mut e = emitter();
        let mut events = vec![e.created()];
        events.extend(e.on_text("Hel"));
        events.extend(e.on_text("lo"));
        events.extend(e.finish_completed(usage()));
        assert_eq!(
            names(&events),
            vec![
                "response.created",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        if let ApiEvent::Completed { response } = events.last().unwrap() {
            assert_eq!(response.status, "completed");
            assert_eq!(response.output.len(), 1);
            if let Item::Message { content, .. } = &response.output[0] {
                let ContentPart::OutputText { text, .. } = &content[0];
                assert_eq!(text, "Hello");
            } else {
                panic!("expected message item");
            }
            assert_eq!(response.usage.as_ref().unwrap().total_tokens, 13);
        } else {
            panic!("expected completed");
        }
    }

    #[test]
    fn tool_call_closes_message_and_preserves_call_id() {
        let mut e = emitter();
        let mut events = vec![e.created()];
        events.extend(e.on_text("thinking"));
        let args = json!({"cmd": "echo hi"}).as_object().unwrap().clone();
        events.extend(e.on_tool_call("exec_command", &args));
        events.extend(e.finish_completed(usage()));
        let names = names(&events);
        let first_item_done = names
            .iter()
            .position(|n| *n == "response.output_item.done")
            .unwrap();
        let last_item_added = names
            .iter()
            .rposition(|n| *n == "response.output_item.added")
            .unwrap();
        assert!(
            first_item_done < last_item_added,
            "message must close before call opens"
        );
        assert!(names.contains(&"response.function_call_arguments.delta"));
        assert!(names.contains(&"response.function_call_arguments.done"));
        if let ApiEvent::Completed { response } = events.last().unwrap() {
            assert_eq!(response.output.len(), 2);
            if let Item::FunctionCall {
                call_id,
                name,
                arguments,
                status,
                ..
            } = &response.output[1]
            {
                assert_eq!(name, "exec_command");
                assert_eq!(status, "completed");
                assert!(call_id.starts_with("call_resp_test_"));
                assert_eq!(
                    serde_json::from_str::<Value>(arguments).unwrap(),
                    json!({"cmd": "echo hi"})
                );
            } else {
                panic!("expected function_call item");
            }
        } else {
            panic!("expected completed");
        }
    }

    #[test]
    fn failure_is_not_success() {
        let mut e = emitter();
        let mut events = vec![e.created()];
        events.extend(e.on_text("partial"));
        events.extend(e.finish_failed("engine_error", "boom"));
        assert_eq!(
            names(&events).last(),
            Some(&"response.failed")
        );
        if let ApiEvent::Failed { response } = events.last().unwrap() {
            assert_eq!(response.status, "failed");
            assert_eq!(response.error.as_ref().unwrap()["code"], "engine_error");
        } else {
            panic!("expected failed");
        }
        assert!(e.finish_completed(usage()).is_empty());
    }

    #[test]
    fn incomplete_carries_reason() {
        let mut e = emitter();
        let events = e.finish_incomplete(usage());
        if let ApiEvent::Incomplete { response } = events.last().unwrap() {
            assert_eq!(response.status, "incomplete");
            assert_eq!(
                response.incomplete_details.as_ref().unwrap()["reason"],
                "max_output_tokens"
            );
        } else {
            panic!("expected incomplete");
        }
    }

    #[test]
    fn serializes_with_protocol_type_tags() {
        let mut e = emitter();
        let events = e.on_text("x");
        let value = serde_json::to_value(&events[0]).unwrap();
        assert_eq!(value["type"], "response.output_item.added");
        assert_eq!(value["item"]["type"], "message");
        let delta = serde_json::to_value(&events[2]).unwrap();
        assert_eq!(delta["type"], "response.output_text.delta");
        assert_eq!(delta["delta"], "x");
    }
}
