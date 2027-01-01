//! W16: local HTTP/SSE Responses API adapter over the engine Runner.
//!
//! Layering keeps transport independent of model execution:
//! `protocol` (request subset) -> `template` (ChatML rendering) ->
//! `backend` (Scheduler boundary) -> `toolparse` + `events` (protocol event
//! mapping) -> `http` (SSE framing, disconnect cancellation).

pub mod backend;
pub mod events;
pub mod http;
pub mod protocol;
pub mod setup;
pub mod tags;
pub mod template;
pub mod toolparse;
