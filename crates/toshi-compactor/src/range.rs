//! The range a stage reads: the checks it must pass before anything is stored or written, what it costs in
//! tokens, and the shrunk input a retry reads.
//!
//! A range is refused, `INVALID_ARGUMENT` on the field at fault, when it holds no step, a step with no id or a
//! repeated one, a step of no kind, steps out of order, or a tool call with no id. A summary range is also
//! refused when it holds only one step (`PRECONDITION_FAILED`: a summary needs more than one candidate),
//! when it opens on a tool result whose call is before it, or when it ends between a tool call and its
//! result. A range past [`MAX_STEPS`] steps or [`MAX_RANGE_BYTES`] bytes is refused `TOO_LARGE`.

use std::collections::HashSet;

use crate::ir::{Part, ReasoningWeight, Turn};

pub const MAX_STEPS: usize = 10_000;
pub const MAX_RANGE_BYTES: usize = 32 * 1024 * 1024;
pub const BYTES_PER_TOKEN: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeKind {
    Offload,
    Summary,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeError {
    InvalidArgument,
    PreconditionFailed,
    TooLarge,
    Internal,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ValidationError {
    pub kind: RangeError,
    pub field: String,
    pub message: String,
}

impl ValidationError {
    fn new(kind: RangeError, field: &str, message: impl Into<String>) -> Self {
        Self {
            kind,
            field: field.to_owned(),
            message: message.into(),
        }
    }

    fn invalid(field: &str, message: impl Into<String>) -> Self {
        Self::new(RangeError::InvalidArgument, field, message)
    }
}

/// Journal facts that cannot be inferred from the model-visible transcript.
/// A relocated entry has an append sequence outside its logical position.
#[derive(Clone, Copy, Debug, Default)]
pub struct RangeFacts {
    pub missing_kind: bool,
    pub protected_system: bool,
    pub relocated: bool,
    pub serialized_bytes: usize,
}

/// Check the count before projecting a potentially oversized request.
pub fn validate_count(
    len: usize,
    stage: RangeKind,
    max_steps: usize,
) -> Result<(), ValidationError> {
    if len == 0 {
        return Err(ValidationError::invalid("steps", "the range holds no step"));
    }
    if len > max_steps {
        return Err(ValidationError::new(
            RangeError::TooLarge,
            "steps",
            format!("the range holds {len} steps, over {max_steps}"),
        ));
    }
    if stage == RangeKind::Summary && len < 2 {
        return Err(ValidationError::new(
            RangeError::PreconditionFailed,
            "steps",
            "a summary needs more than one candidate step",
        ));
    }
    Ok(())
}

/// Check a contiguous range. Request journal facts lazily, in order, so the byte
/// limit stops the scan without measuring the rest of an oversized request.
pub fn validate_turns_with_bounds(
    steps: &[Turn],
    stage: RangeKind,
    max_steps: usize,
    max_range_bytes: usize,
    facts: impl Fn(usize) -> Result<RangeFacts, String>,
) -> Result<(), ValidationError> {
    validate_count(steps.len(), stage, max_steps)?;
    let mut ids = HashSet::new();
    let mut calls = HashSet::new();
    let mut previous = 0_i64;
    let mut bytes = 0_usize;
    for (at, step) in steps.iter().enumerate() {
        if step.id.is_empty() {
            return Err(ValidationError::invalid(
                &format!("steps[{at}].id"),
                "a step in the range has no id",
            ));
        }
        if !ids.insert(step.id.as_str()) {
            return Err(ValidationError::invalid(
                &format!("steps[{at}].id"),
                format!("step {} is in the range twice", step.id),
            ));
        }
        let facts = facts(at).map_err(|why| ValidationError::new(RangeError::Internal, "", why))?;
        if facts.missing_kind {
            return Err(ValidationError::invalid(
                &format!("steps[{at}].kind"),
                format!("step {} has no kind", step.id),
            ));
        }
        if stage == RangeKind::Summary && facts.protected_system {
            return Err(ValidationError::new(
                RangeError::PreconditionFailed,
                "steps",
                "a system instruction must stay outside the summary range",
            ));
        }
        if step.sequence != 0 && !facts.relocated {
            if step.sequence <= previous {
                return Err(ValidationError::invalid(
                    &format!("steps[{at}].sequence"),
                    format!("step {} is out of order", step.id),
                ));
            }
            previous = step.sequence;
        }
        if step.is_tool() && step.tool_call_id.is_empty() {
            return Err(ValidationError::invalid(
                &format!("steps[{at}].tool_call_id"),
                format!("tool step {} answers no call", step.id),
            ));
        }
        for (index, call) in step.tool_calls.iter().enumerate() {
            if call.id.is_empty() || !calls.insert(call.id.as_str()) {
                return Err(ValidationError::invalid(
                    &format!("steps[{at}].tool_calls[{index}].id"),
                    format!("a tool call of step {} has no id of its own", step.id),
                ));
            }
        }
        bytes = bytes.saturating_add(facts.serialized_bytes);
        if bytes > max_range_bytes {
            return Err(ValidationError::new(
                RangeError::TooLarge,
                "steps",
                format!("the range is over {max_range_bytes} bytes"),
            ));
        }
    }
    if stage == RangeKind::Summary {
        paired(steps)?;
    }
    Ok(())
}

/// A summary range neither opens on a result whose call is before it nor ends between a call and its result,
/// so every call it replaces has its result replaced with it. A nested call has no separate tool result step of its own.
fn paired(steps: &[Turn]) -> Result<(), ValidationError> {
    let mut open: HashSet<&str> = HashSet::new();
    for (at, step) in steps.iter().enumerate() {
        if step.is_tool() && !open.remove(step.tool_call_id.as_str()) {
            return Err(ValidationError::invalid(
                &format!("steps[{at}].tool_call_id"),
                format!(
                    "the range cuts between tool call {} and its result",
                    step.tool_call_id
                ),
            ));
        }
        open.extend(
            step.tool_calls
                .iter()
                .filter(|call| !call.nested)
                .map(|call| call.id.as_str()),
        );
    }
    match open.iter().next() {
        Some(id) => Err(ValidationError::invalid(
            "steps",
            format!("the range ends between tool call {id} and its result"),
        )),
        None => Ok(()),
    }
}

/// Raw byte sum of non-tool step text (never spilled in `prompt::segments`), a strict
/// lower bound on a standalone summarizer call's serialized JSON payload.
pub fn non_tool_text_bytes(steps: &[Turn]) -> usize {
    steps
        .iter()
        .filter(|step| !step.is_tool())
        .flat_map(|step| step.parts.iter())
        .map(|part| match part {
            Part::Text(text) => text.len(),
            _ => 0,
        })
        .fold(0usize, usize::saturating_add)
}

/// The bytes a turn puts before the model, including its tool calls.
pub fn turn_content_bytes(turn: &Turn, reasoning: ReasoningWeight) -> usize {
    turn.content_bytes(reasoning)
}

fn total_bytes(steps: &[Turn], reasoning: ReasoningWeight) -> usize {
    steps
        .iter()
        .map(|turn| turn.content_bytes(reasoning))
        .fold(0, usize::saturating_add)
}

/// An estimate of a text's tokens: four bytes a token, rounded up.
pub fn tokens_of_bytes(bytes: usize) -> i64 {
    i64::try_from(bytes.div_ceil(BYTES_PER_TOKEN)).unwrap_or(i64::MAX)
}

/// An estimate of the steps' tokens.
pub fn tokens(steps: &[Turn], reasoning: ReasoningWeight) -> i64 {
    tokens_of_bytes(total_bytes(steps, reasoning))
}

/// The shrunk input: whole exchanges cut, oldest first, until what is left is at most half the range, and
/// never the newest exchange. An exchange is a `user` step and what follows it up to the next one; steps
/// before the first `user` step are an exchange of their own.
pub fn shrink_turns(steps: &[Turn], reasoning: ReasoningWeight) -> &[Turn] {
    let total: usize = total_bytes(steps, reasoning);
    let mut left = total;
    let mut newest = 0;
    let mut open = HashSet::new();
    for (at, step) in steps.iter().enumerate() {
        if (at == 0 || step.is_user()) && open.is_empty() {
            newest = at;
            if left <= total / 2 {
                break;
            }
        }
        if step.is_tool() {
            open.remove(step.tool_call_id.as_str());
        }
        open.extend(
            step.tool_calls
                .iter()
                .filter(|call| !call.nested)
                .map(|call| call.id.as_str()),
        );
        left = left.saturating_sub(step.content_bytes(reasoning));
    }
    &steps[newest..]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Role, ToolCall};

    fn user(id: &str, text: &str) -> Turn {
        Turn {
            id: id.into(),
            role: Role::User,
            parts: vec![Part::Text(text.into())],
            ..Turn::default()
        }
    }

    #[test]
    fn wire_bounds_and_nested_call_pairing_are_independent() {
        let mut steps = [user("1", "task"), user("2", "continue")];
        steps[0].tool_calls.push(ToolCall {
            id: "call".into(),
            nested: true,
            ..ToolCall::default()
        });
        let validate = |steps: &[Turn], cap| {
            validate_turns_with_bounds(steps, RangeKind::Summary, 2, cap, |_| {
                Ok(RangeFacts {
                    serialized_bytes: 10,
                    ..RangeFacts::default()
                })
            })
        };
        assert_eq!(validate(&steps, 20), Ok(()));
        assert_eq!(validate(&steps, 19).unwrap_err().kind, RangeError::TooLarge);
        steps[0].tool_calls[0].nested = false;
        assert_eq!(
            validate(&steps, 20).unwrap_err().kind,
            RangeError::InvalidArgument
        );
    }

    #[test]
    fn shrinking_keeps_an_open_exchange_and_the_newest_user() {
        let mut steps = [
            user("1", "long opening message"),
            user("2", "next"),
            user("3", "end"),
        ];
        let weight: ReasoningWeight = |_, _, _| unreachable!();
        assert_eq!(shrink_turns(&steps, weight), &steps[1..]);
        steps[0].tool_calls.push(ToolCall {
            id: "call".into(),
            ..ToolCall::default()
        });
        steps[2].role = Role::Tool;
        steps[2].tool_call_id = "call".into();
        assert_eq!(shrink_turns(&steps, weight), steps);
    }

    #[test]
    fn token_estimate_counts_calls_and_rounds_once_per_range() {
        let mut turn = user("1", "é");
        turn.parts.push(Part::Reasoning {
            text: "a".into(),
            summary: "b".into(),
            opaque_len: 90,
        });
        turn.tool_calls.push(ToolCall {
            name: "read".into(),
            arguments: "{}".into(),
            ..ToolCall::default()
        });
        let weight: ReasoningWeight = |text, summary, opaque| {
            assert_eq!((text, summary, opaque), (1, 1, 90));
            3
        };
        assert_eq!(turn_content_bytes(&turn, weight), 11);
        let steps = [turn, user("2", "!")];
        assert_eq!(non_tool_text_bytes(&steps), 3);
        assert_eq!(tokens(&steps, weight), 3);
        assert_eq!(tokens_of_bytes(13), 4);
    }
}
