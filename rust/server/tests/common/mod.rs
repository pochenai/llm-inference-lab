//! In-memory fake backend and SSE test utilities (no GPU required).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use engine::error::EngineError;
use engine::scheduler::RequestStats;
use engine::types::RequestId;
use futures::stream;
use server::backend::{Generation, GenerationBackend};
use server::protocol::ApiError;
use serde_json::Value;

pub struct FakeBackend {
    model: String,
    deltas: Vec<Result<String, EngineError>>,
    delay: Duration,
    pub prompts: Arc<Mutex<Vec<String>>>,
    pub cancels: Arc<Mutex<Vec<RequestId>>>,
    pub in_flight: Arc<AtomicUsize>,
    cancelled: Arc<Mutex<HashMap<RequestId, Arc<AtomicBool>>>>,
    next_id: AtomicU64,
    pub overloaded: AtomicBool,
    pub generated_tokens: AtomicUsize,
}

impl FakeBackend {
    pub fn new(deltas: Vec<Result<String, EngineError>>, delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            model: "test-model".into(),
            deltas,
            delay,
            prompts: Arc::new(Mutex::new(Vec::new())),
            cancels: Arc::new(Mutex::new(Vec::new())),
            in_flight: Arc::new(AtomicUsize::new(0)),
            cancelled: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            overloaded: AtomicBool::new(false),
            generated_tokens: AtomicUsize::new(3),
        })
    }

    pub fn text(text: &str) -> Arc<Self> {
        Self::new(
            text.chars().map(|c| Ok(c.to_string())).collect(),
            Duration::ZERO,
        )
    }
}

struct InFlightGuard {
    in_flight: Arc<AtomicUsize>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

impl GenerationBackend for FakeBackend {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn generate(&self, prompt: String, _max_new_tokens: usize) -> Result<Generation, ApiError> {
        if self.overloaded.load(Ordering::SeqCst) {
            return Err(ApiError::overloaded("fake admission cap"));
        }
        let request_id = self.next_id.fetch_add(1, Ordering::SeqCst);
        self.prompts.lock().unwrap().push(prompt);
        self.in_flight.fetch_add(1, Ordering::SeqCst);
        let flag = Arc::new(AtomicBool::new(false));
        self.cancelled.lock().unwrap().insert(request_id, flag.clone());
        let guard = InFlightGuard {
            in_flight: self.in_flight.clone(),
        };
        let deltas = self.deltas.clone();
        let delay = self.delay;
        let stream = stream::unfold((0usize, guard, false), move |(index, guard, done)| {
            let flag = flag.clone();
            let deltas = deltas.clone();
            async move {
                if done {
                    return None;
                }
                if flag.load(Ordering::SeqCst) {
                    return Some((Err(EngineError::Cancelled), (index, guard, true)));
                }
                if index >= deltas.len() {
                    return None;
                }
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                let item = deltas[index].clone();
                let next_done = item.is_err();
                Some((item, (index + 1, guard, next_done)))
            }
        });
        Ok(Generation {
            request_id,
            deltas: Box::pin(stream),
        })
    }

    fn cancel(&self, request_id: RequestId) {
        self.cancels.lock().unwrap().push(request_id);
        if let Some(flag) = self.cancelled.lock().unwrap().get(&request_id) {
            flag.store(true, Ordering::SeqCst);
        }
    }

    fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }

    fn prompt_tokens(&self, prompt: &str) -> Result<usize, ApiError> {
        Ok(prompt.split_whitespace().count())
    }

    fn take_stats(&self, _request_id: RequestId) -> Option<RequestStats> {
        Some(RequestStats {
            elapsed: Duration::from_millis(10),
            time_to_first_text: Some(Duration::from_millis(1)),
            generated_tokens: Some(self.generated_tokens.load(Ordering::SeqCst)),
        })
    }
}

/// Incremental SSE frame parser used to validate event framing under arbitrary
/// network chunk boundaries.
#[derive(Default)]
pub struct SseReader {
    buffer: String,
    pub events: Vec<(String, Value)>,
    event_name: String,
    data_lines: Vec<String>,
}

impl SseReader {
    pub fn feed(&mut self, chunk: &[u8]) {
        self.buffer.push_str(&String::from_utf8_lossy(chunk));
        let mut start = 0;
        while let Some(rel) = self.buffer[start..].find('\n') {
            let pos = start + rel;
            let line = self.buffer[start..pos].trim_end_matches('\r').to_string();
            self.line(&line);
            start = pos + 1;
        }
        self.buffer.drain(..start);
    }

    fn line(&mut self, line: &str) {
        if line.is_empty() {
            if !self.data_lines.is_empty() {
                let data = self.data_lines.join("\n");
                let value: Value = serde_json::from_str(&data).expect("SSE data must be JSON");
                let name = if self.event_name.is_empty() {
                    value["type"].as_str().unwrap_or("message").to_string()
                } else {
                    self.event_name.clone()
                };
                self.events.push((name, value));
            }
            self.event_name.clear();
            self.data_lines.clear();
            return;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.event_name = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("data:") {
            self.data_lines.push(rest.trim_start().to_string());
        }
        // Comments (keep-alive) and other fields are ignored.
    }
}

pub fn parse_sse(bytes: &[u8]) -> Vec<(String, Value)> {
    let mut reader = SseReader::default();
    reader.feed(bytes);
    reader.events
}

pub fn base_request(input: Value) -> Value {
    serde_json::json!({
        "model": "test-model",
        "stream": true,
        "input": input,
        "store": false,
    })
}

pub fn user_message(text: &str) -> Value {
    serde_json::json!({
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": text}],
    })
}
