//! The summarizer's request: the system prompt, the range as segments, its journal citation, the focus,
//! the sections and the budget. What the range holds is data, never markup: `<`, `>` and `&` in it are
//! escaped, so no text in a step can close the `<conversation>` element or open another.

use serde_json::{Value, json};

use crate::ir::{BlobInfo, Part, Role, Turn};

/// The system prompt.
pub const SYSTEM: &str = "You compress an agent conversation for continued work. Preserve decisions, constraints, and next actions. Omit pleasantries. Do not invent facts.";

/// The line the summary step opens with, before the summary itself.
pub const CONTINUATION: &str =
    "This is a summary of the earlier conversation. Continue from it without mentioning it.";

/// The id of the system prompt's block when the request may reuse a warm session process.
pub const SYSTEM_BLOCK: &str = "toshi.compactor/system";

/// The id of the system prompt's block when the request must run standalone (sanitized or shrunk retry).
pub const SYSTEM_BLOCK_STANDALONE: &str = "toshi.compactor/system/standalone";

/// Whether a standalone summary request may reuse a warm engine process holding the session history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SummaryPromptMode {
    /// Unsanitized full-range request; eligible for warm-cache compaction reuse.
    WarmEligible,
    /// Sanitized or shrunk retry request; must never reuse a warm process.
    Standalone,
}

impl SummaryPromptMode {
    pub fn system_block_id(self) -> &'static str {
        match self {
            Self::WarmEligible => SYSTEM_BLOCK,
            Self::Standalone => SYSTEM_BLOCK_STANDALONE,
        }
    }
}

/// What one summary is asked from: the range's segments, its first and last step, the journal citation, the focus,
/// the session's original request when it is known, the anchor and invariants an earlier summary carries, and
/// the token budget.
pub struct Ask<'a, T = Turn> {
    pub steps: &'a [T],
    pub first: &'a str,
    pub last: &'a str,
    pub history: &'a str,
    pub focus: &'a str,
    /// The request the Overview must restate. Every try carries it, since the shrunk range may hold none of it.
    pub original: Option<&'a str>,
    /// The earlier summary the range opens with, when there is one: the segments then hold only the steps
    /// that aged out since it (the delta), and the new summary folds them into it.
    pub anchor: Option<&'a str>,
    /// The anchored state's invariants, one labelled line each ([`crate::surgical::AnchoredSummary::render_invariants`]);
    /// empty when there are none.
    pub invariants: &'a str,
    pub budget: i64,
}

impl<'a, T> Ask<'a, T> {
    /// Keep the request context while replacing its transcript projection.
    pub fn with_steps<'b, U>(&'b self, steps: &'b [U]) -> Ask<'b, U> {
        Ask {
            steps,
            first: self.first,
            last: self.last,
            history: self.history,
            focus: self.focus,
            original: self.original,
            anchor: self.anchor,
            invariants: self.invariants,
            budget: self.budget,
        }
    }
}

/// One JSON object per turn. Tool outputs are already sliced by the caller.
pub fn segments(steps: &[Turn]) -> String {
    let segments: Vec<Value> = steps.iter().map(segment).collect();
    escape_json_owned(Value::Array(segments).to_string())
}

fn segment(step: &Turn) -> Value {
    let kind = match step.role {
        Role::User => "user",
        Role::Agent => "agent",
        Role::Tool => "tool",
        Role::Named(name) => name,
        Role::Other => "",
    };
    let mut segment = json!({ "id": step.id, "kind": kind });
    let object = segment.as_object_mut().expect("an object");
    if !step.author.is_empty() {
        object.insert("author".to_owned(), json!(step.author));
    }
    let text = step.text_cow();
    if !text.is_empty() {
        object.insert("text".to_owned(), Value::String(text.into_owned()));
    }
    let reasoning: Vec<&str> = step
        .parts
        .iter()
        .filter_map(|part| match part {
            Part::Reasoning { text, .. } if !text.is_empty() => Some(text.as_str()),
            Part::Reasoning { summary, .. } if !summary.is_empty() => Some(summary.as_str()),
            _ => None,
        })
        .collect();
    if !reasoning.is_empty() {
        object.insert("reasoning".to_owned(), json!(reasoning));
    }
    let media: Vec<String> = step
        .parts
        .iter()
        .filter_map(|part| match part {
            Part::Blob(blob) => Some(media_stand_in(blob)),
            Part::FileRef(path) => Some(format!("[file {path}]")),
            Part::Diff(diff) => Some(diff.clone()),
            _ => None,
        })
        .collect();
    if !media.is_empty() {
        object.insert("attachments".to_owned(), json!(media));
    }
    if !step.tool_calls.is_empty() {
        let calls: Vec<Value> = step
            .tool_calls
            .iter()
            .map(|call| json!({ "id": call.id, "name": call.name, "arguments": call.arguments }))
            .collect();
        object.insert("tool_calls".to_owned(), json!(calls));
    }
    if !step.tool_call_id.is_empty() {
        object.insert("tool_call_id".to_owned(), json!(step.tool_call_id));
    }
    segment
}

/// JSON text with `<`, `>` and `&` written as escapes, which reads back as the same JSON.
fn escape_json_owned(text: String) -> String {
    if !text.contains(['&', '<', '>']) {
        return text;
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(idx) = rest.find(['&', '<', '>']) {
        out.push_str(&rest[..idx]);
        match rest.as_bytes()[idx] {
            b'&' => out.push_str("\\u0026"),
            b'<' => out.push_str("\\u003c"),
            b'>' => out.push_str("\\u003e"),
            _ => unreachable!(),
        }
        rest = &rest[idx + 1..];
    }
    out.push_str(rest);
    out
}

/// Text with `<`, `>` and `&` written as entities, for the focus.
pub fn escape_text(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// The user message that asks for the summary.
pub fn render(ask: &Ask<'_>) -> String {
    format!(
        "<conversation>\n{}\n</conversation>\n{}",
        segments(ask.steps),
        instructions(ask, turns_have_coding_signals(ask.steps))
    )
}

/// Coding, file, and shell tools whose presence switches the summary prompt from neutral to coding details.
const CODING_TOOLS: [&str; 15] = [
    "read",
    "read_file",
    "write",
    "write_file",
    "edit",
    "edit_file",
    "multi_edit",
    "patch",
    "apply_patch",
    "shell",
    "bash",
    "grep",
    "glob",
    "code_search",
    "run_code",
];

pub fn is_coding_tool_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    let base = lower
        .rsplit(['.', '/', ':'])
        .next()
        .unwrap_or(lower.as_str());
    CODING_TOOLS.contains(&base)
}

/// Whether `steps` contain any coding tool call, file reference, or diff attachment.
pub fn turns_have_coding_signals(steps: &[Turn]) -> bool {
    steps.iter().any(|step| {
        step.tool_calls
            .iter()
            .any(|call| is_coding_tool_name(&call.name))
            || step
                .parts
                .iter()
                .any(|part| matches!(part, Part::FileRef(_) | Part::Diff(_)))
    })
}

pub fn coding_invariants(invariants: &str) -> bool {
    invariants.lines().any(|line| {
        let trimmed = line.trim_start();
        trimmed.starts_with("- File: ") || trimmed.starts_with("- Failing test: ")
    })
}

/// The user message that asks for the summary when the call forks the parent's prefix: the range is the
/// conversation above it, byte-identical to the parent's, so only the instructions follow.
pub fn render_forked(ask: &Ask<'_>) -> String {
    render_forked_with_coding(ask, turns_have_coding_signals(ask.steps))
}

/// Reuse a cached parent without projecting its entire transcript.
pub fn render_forked_with_coding<T>(ask: &Ask<'_, T>, coding: bool) -> String {
    format!(
        "Stop the task. Summarize the conversation above for continued work instead of answering it.\n{}",
        instructions(ask, coding)
    )
}

/// What follows the range in either prompt: the history note, the focus, the original request, the anchor,
/// the invariants, the sections and the budget.
fn instructions<T>(ask: &Ask<'_, T>, coding: bool) -> String {
    let key_details = if coding || coding_invariants(ask.invariants) {
        "Decisions with rationale; files/commands touched; errors and their fixes; identifiers (functions, flags, paths) needed to continue. When the range holds reasoning, also the hypotheses considered and which were ruled out. One bullet per fact."
    } else {
        "Decisions with rationale; tools called and key results; errors and their resolutions; identifiers (ids, references, parameters) needed to continue. When the range holds reasoning, also the hypotheses considered and which were ruled out. One bullet per fact."
    };
    format!(
        "<history_note>\nSteps {first}–{last} remain in the session journal. Cite {history}, not a file or blob.\n</history_note>\n<focus>{focus}</focus>\n{original}{anchor}{invariants}Write the summary with exactly these sections:\n## Overview\nWhat the user is trying to accomplish, current understanding, and the plan. Restate the user's original request in it{restate}.\n## Key Details & Breadcrumbs\n{key_details}\n## Current State\nWhat is done, what is in flight, what is blocked, and the exact next action(s).\nConstraints: ≤ {budget} tokens; no code blocks longer than 5 lines; no secrets. Call no tools.",
        first = escape_text(ask.first),
        last = escape_text(ask.last),
        history = escape_text(ask.history),
        focus = escape_text(ask.focus),
        original = ask
            .original
            .map(|original| format!("<original_request>{}</original_request>\n", escape_text(original)))
            .unwrap_or_default(),
        anchor = ask
            .anchor
            .map(|anchor| format!("<anchor>\n{}\n</anchor>\nThe summary so far is in <anchor>, and <conversation> holds only the steps since it. Keep every fact in <anchor> that still stands and fold the new steps into it.\n", escape_text(anchor)))
            .unwrap_or_default(),
        invariants = if ask.invariants.trim().is_empty() {
            String::new()
        } else {
            format!("<invariants>\n{}</invariants>\nCarry every line of <invariants> into Key Details & Breadcrumbs or Current State.\n", escape_text(ask.invariants))
        },
        key_details = key_details,
        restate = if ask.original.is_some() { ", as <original_request> gives it" } else { "" },
        budget = ask.budget,
    )
}

/// The settings that would let a forked call write the prompt cache; a fork strips them.
pub const CACHE_WRITE_SETTINGS: [&str; 4] = [
    "cache_retention",
    "cacheRetention",
    "prompt_cache_retention",
    "extended_prompt_cache_retention",
];

/// The settings that would force or bound the parent call's output shape, such as a forced tool choice; a fork
/// strips them, since the summary is free text. None of them changes the cached prefix.
pub const OUTPUT_FORCING_SETTINGS: [&str; 6] = [
    "tool_choice",
    "toolChoice",
    "parallel_tool_calls",
    "response_format",
    "max_tokens",
    "max_output_tokens",
];

/// The stand-in for a media blob: what it is and the path `read` reopens it at.
pub fn media_stand_in(blob: &BlobInfo) -> String {
    let name = if blob.name.is_empty() {
        "media"
    } else {
        blob.name.as_str()
    };
    let mut text = format!(
        "[{name}, {}, {} bytes: agent://blob/{}",
        blob.media_type, blob.size, blob.digest
    );
    if !blob.preview.is_empty() {
        text.push_str("; ");
        text.push_str(&blob.preview);
    }
    text.push(']');
    // A description, such as a vision role's caption, says what the media shows; it follows the stand-in.
    if !blob.description.is_empty() {
        text.push(' ');
        text.push_str(&blob.description);
    }
    text
}

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;
