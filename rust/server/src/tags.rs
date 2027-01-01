//! XML-style tag helpers for the Qwen3.5 tool-call format.
//!
//! Tags are assembled from names instead of written as literals so the
//! template text, parser needles and tests all share one definition.

pub const TOOL_CALL: &str = "tool_call";
pub const FUNCTION: &str = "function";
pub const PARAMETER: &str = "parameter";
pub const TOOL_RESPONSE: &str = "tool_response";
pub const THINK: &str = "think";

pub fn open(name: &str) -> String {
    format!("<{name}>")
}

pub fn close(name: &str) -> String {
    format!("</{name}>")
}

pub fn function_open(name: &str) -> String {
    format!("<{FUNCTION}={name}>")
}

pub fn parameter_open(name: &str) -> String {
    format!("<{PARAMETER}={name}>")
}

pub fn tool_call_open() -> String {
    open(TOOL_CALL)
}

pub fn tool_call_close() -> String {
    close(TOOL_CALL)
}

pub fn tool_response_open() -> String {
    open(TOOL_RESPONSE)
}

pub fn tool_response_close() -> String {
    close(TOOL_RESPONSE)
}

pub fn think_open() -> String {
    open(THINK)
}

pub fn think_close() -> String {
    close(THINK)
}

/// ChatML turn markers.
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";

/// Non-thinking assistant generation prefix (`enable_thinking = false`).
pub fn generation_prefix() -> String {
    format!(
        "{IM_START}assistant\n{}\n\n{}\n\n",
        think_open(),
        think_close()
    )
}
