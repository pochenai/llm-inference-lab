//! Boundary between the HTTP adapter and engine execution.
//!
//! The adapter only sees text deltas, cancellation and stats through
//! `GenerationBackend`; the engine implementation wraps the existing
//! Scheduler/Runner without any model or scheduler changes.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use engine::error::EngineError;
use engine::scheduler::{RequestStats, Scheduler, SchedulerObserver};
use engine::types::{RequestId, SamplingConfig, SessionRequest};
use futures::stream::BoxStream;
use futures::StreamExt;
use tokenizers::Tokenizer;

use crate::protocol::ApiError;

pub struct Generation {
    pub request_id: RequestId,
    pub deltas: BoxStream<'static, Result<String, EngineError>>,
}

pub trait GenerationBackend: Send + Sync + 'static {
    fn model_name(&self) -> &str;
    fn generate(&self, prompt: String, max_new_tokens: usize) -> Result<Generation, ApiError>;
    fn cancel(&self, request_id: RequestId);
    fn in_flight(&self) -> usize;
    fn prompt_tokens(&self, prompt: &str) -> Result<usize, ApiError>;
    fn take_stats(&self, request_id: RequestId) -> Option<RequestStats>;
}

pub fn engine_error_to_api(error: &EngineError) -> ApiError {
    match error {
        EngineError::Overloaded(message) => ApiError::overloaded(message.clone()),
        EngineError::InvalidInput(message) => ApiError::invalid(message.clone()),
        EngineError::SessionLost(id) => {
            ApiError::invalid(format!("session {id} is unavailable; resend full history"))
        }
        EngineError::Cancelled => ApiError {
            status: 499,
            code: "cancelled".into(),
            message: "request cancelled".into(),
            kind: "invalid_request_error".into(),
        },
        other => ApiError::internal(other.to_string()),
    }
}

pub type StatsMap = Arc<Mutex<HashMap<RequestId, RequestStats>>>;

/// Observer recording per-request completion stats for usage reporting.
pub fn stats_observer(stats: StatsMap) -> impl SchedulerObserver {
    move |request_id: RequestId, request_stats: &RequestStats, _result: &Result<(), EngineError>| {
        stats
            .lock()
            .expect("stats map poisoned")
            .insert(request_id, *request_stats);
    }
}

pub struct EngineBackend {
    scheduler: Scheduler,
    model_name: String,
    tokenizer: Tokenizer,
    stats: StatsMap,
}

impl EngineBackend {
    pub fn new(
        scheduler: Scheduler,
        model_name: String,
        tokenizer: Tokenizer,
        stats: StatsMap,
    ) -> Self {
        Self {
            scheduler,
            model_name,
            tokenizer,
            stats,
        }
    }
}

impl GenerationBackend for EngineBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn generate(&self, prompt: String, max_new_tokens: usize) -> Result<Generation, ApiError> {
        let mut request = SessionRequest::new(None, prompt);
        request.sampling = Some(SamplingConfig {
            max_new_tokens: Some(max_new_tokens),
            ..Default::default()
        });
        let (request_id, stream) = self
            .scheduler
            .execute_stream_cancellable(request)
            .map_err(|error| engine_error_to_api(&error))?;
        let deltas = stream.filter_map(|item| async move {
            match item {
                Ok(response) if response.output.is_empty() => None,
                Ok(response) => Some(Ok(response.output)),
                Err(error) => Some(Err(error)),
            }
        });
        Ok(Generation {
            request_id,
            deltas: Box::pin(deltas),
        })
    }

    fn cancel(&self, request_id: RequestId) {
        self.scheduler.cancel_request(request_id);
    }

    fn in_flight(&self) -> usize {
        self.scheduler.in_flight_requests()
    }

    fn prompt_tokens(&self, prompt: &str) -> Result<usize, ApiError> {
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|error| ApiError::internal(format!("tokenization failed: {error}")))?;
        Ok(encoding.get_ids().len())
    }

    fn take_stats(&self, request_id: RequestId) -> Option<RequestStats> {
        self.stats.lock().expect("stats map poisoned").remove(&request_id)
    }
}
