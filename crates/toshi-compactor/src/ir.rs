//! Model-visible transcript. Binary payloads are represented by their lengths,
//! and journal / visibility metadata stays with the caller.

use std::borrow::Cow;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Role {
    User,
    Agent,
    Tool,
    /// Preserve the label of non-conversational journal entries in segments.
    Named(&'static str),
    #[default]
    Other,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToolStatus {
    Succeeded,
    #[default]
    Unspecified,
    Failed,
    Other,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
    /// Nested calls have no separate result to wait for at a range boundary.
    pub nested: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlobInfo {
    pub name: String,
    pub media_type: String,
    pub size: u64,
    pub digest: String,
    pub preview: String,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    Text(String),
    Diff(String),
    FileRef(String),
    Blob(BlobInfo),
    Reasoning {
        text: String,
        summary: String,
        opaque_len: usize,
    },
    Other {
        approx_bytes: usize,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Turn {
    pub id: String,
    pub sequence: i64,
    pub role: Role,
    pub author: String,
    pub tool_call_id: String,
    pub status: ToolStatus,
    pub parts: Vec<Part>,
    pub tool_calls: Vec<ToolCall>,
    pub is_summary: bool,
}

/// The caller's policy for weighting reasoning text, summary and opaque bytes.
pub type ReasoningWeight = fn(usize, usize, usize) -> usize;

impl Turn {
    pub fn is_user(&self) -> bool {
        self.role == Role::User
    }

    pub fn is_agent(&self) -> bool {
        self.role == Role::Agent
    }

    pub fn is_tool(&self) -> bool {
        self.role == Role::Tool
    }

    pub fn text_cow(&self) -> Cow<'_, str> {
        join_text(self.parts.iter().filter_map(|part| match part {
            Part::Text(text) => Some(text.as_str()),
            _ => None,
        }))
    }

    pub fn text_of(&self) -> String {
        self.text_cow().into_owned()
    }

    pub fn content_bytes(&self, reasoning: ReasoningWeight) -> usize {
        let parts = self.parts.iter().map(|part| match part {
            Part::Text(text) | Part::Diff(text) | Part::FileRef(text) => text.len(),
            Part::Reasoning {
                text,
                summary,
                opaque_len,
            } => reasoning(text.len(), summary.len(), *opaque_len),
            Part::Blob(blob) => blob.preview.len() + blob.digest.len(),
            Part::Other { approx_bytes } => *approx_bytes,
        });
        let calls = self
            .tool_calls
            .iter()
            .map(|call| call.name.len() + call.arguments.len());
        parts.chain(calls).fold(0, usize::saturating_add)
    }
}

/// Borrow a single text part (the common case), joining multiple parts with newlines.
pub fn join_text<'a>(mut parts: impl Iterator<Item = &'a str>) -> Cow<'a, str> {
    let Some(first) = parts.next() else {
        return std::borrow::Cow::Borrowed("");
    };
    let Some(second) = parts.next() else {
        return std::borrow::Cow::Borrowed(first);
    };
    let mut joined = String::with_capacity(first.len() + 1 + second.len());
    joined.push_str(first);
    joined.push('\n');
    joined.push_str(second);
    for rest in parts {
        joined.push('\n');
        joined.push_str(rest);
    }
    std::borrow::Cow::Owned(joined)
}
