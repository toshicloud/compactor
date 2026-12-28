//! Mechanical extraction and anchored iterative summarization.
//!
//! - **Mechanical extraction** ([`MechanicalInvariants`], [`extract_mechanical_invariants`]) reads the
//!   facts a summary must never lose straight off the steps, with no model call.
//! - **Anchored iterative summarization** ([`AnchoredSummary`]) merges each compaction's delta and its
//!   mechanical invariants into structured state carried on the summary step, instead of re-summarizing
//!   prior prose from scratch.

use std::collections::HashSet;

use crate::ir::Turn;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The most items an invariant list keeps; past it the oldest unprotected items go first.
pub const MAX_INVARIANT_ITEMS: usize = 32;

/// The earliest items `cap` protects from eviction: the foundational Day-1 items at the head of a list.
pub const PROTECTED_FOUNDATION_ITEMS: usize = 8;

/// The most protected items `cap` keeps, so recent items always keep at least half the list.
pub const MAX_PROTECTED_ITEMS: usize = MAX_INVARIANT_ITEMS / 2;

/// Lowercase prefixes marking an item as explicitly pinned, matched after trim and an optional bullet.
const PROTECTED_PREFIXES: [&str; 5] = [
    "pinned:",
    "decision:",
    "constraint:",
    "invariant:",
    "[pinned]",
];

/// The most characters an extracted item keeps.
pub const MAX_INVARIANT_CHARS: usize = 240;

/// The tools whose path argument names a file the session touched.
const FILE_TOOLS: [&str; 7] = [
    "read",
    "read_file",
    "write",
    "edit",
    "patch",
    "multi_edit",
    "apply_patch",
];

/// The arguments that name a call's file.
const PATH_KEYS: [&str; 3] = ["path", "file_path", "file"];

/// The tools that write the session's task list; each call holds the whole list.
const TASK_TOOLS: [&str; 7] = [
    "task",
    "todo_write",
    "todowrite",
    "todo",
    "update_plan",
    "task_list",
    "tasks",
];

/// Task snapshots are carried as structured goals, not external observations.
fn task_snapshot<'a>(
    name: &str,
    arguments: &'a serde_json::Map<String, Value>,
) -> Option<&'a [Value]> {
    if !TASK_TOOLS.contains(&name) {
        return None;
    }
    TASK_LIST_KEYS
        .iter()
        .find_map(|key| arguments.get(*key)?.as_array().map(Vec::as_slice))
}

/// The keys a task-list call holds its items under.
const TASK_LIST_KEYS: [&str; 4] = ["todos", "tasks", "plan", "items"];

/// The keys a task item holds its text under.
const TASK_TEXT_KEYS: [&str; 5] = ["content", "title", "task", "step", "text"];

/// The task statuses that close a task.
const TASK_CLOSED: [&str; 5] = ["completed", "done", "dropped", "cancelled", "canceled"];

/// The line prefixes that pin a decision, matched case-insensitively after an optional bullet.
const DECISION_PREFIXES: [&str; 4] = ["decision:", "decided:", "pinned:", "[pinned]"];

/// The words that make a user's sentence a constraint, matched case-insensitively as whole words.
const CONSTRAINT_MARKERS: [&str; 9] = [
    "must",
    "never",
    "always",
    "don't",
    "do not",
    "avoid",
    "shouldn't",
    "should not",
    "required",
];

/// The facts a summary must never lose, read mechanically off a range's steps: no model call, so the same
/// steps always give the same invariants.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct MechanicalInvariants {
    /// Files a `read`, `write`, `edit` or `patch` call named, once each, in order.
    pub touched_files: Vec<String>,
    /// Open tasks: the latest task-list call's open items, and `- [ ]` items a user wrote.
    pub active_goals_tasks: Vec<String>,
    /// Tasks the range closed: a task-list item marked done or cancelled, or a `- [x]` item.
    pub completed_tasks: Vec<String>,
    /// Tests whose latest result in the range is a failure.
    pub failing_tests: Vec<String>,
    /// Tests whose latest result in the range is a pass, which clears an earlier failure.
    pub passing_tests: Vec<String>,
    /// Lines that open with `Decision:`, `Decided:` or `Pinned:`, from the user or the agent.
    pub pinned_decisions: Vec<String>,
    /// The user's sentences that say must, never, always, don't, avoid or required.
    pub user_constraints: Vec<String>,
}

impl MechanicalInvariants {
    /// Whether nothing was extracted.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.touched_files.is_empty()
            && self.active_goals_tasks.is_empty()
            && self.completed_tasks.is_empty()
            && self.failing_tests.is_empty()
            && self.passing_tests.is_empty()
            && self.pinned_decisions.is_empty()
            && self.user_constraints.is_empty()
    }
}

/// The mechanical invariants of `steps`, read in order. An earlier summary step the compactor wrote is
/// skipped: its invariants travel in its own [`AnchoredSummary`] state.
#[must_use]
pub fn extract_mechanical_invariants(steps: &[Turn]) -> MechanicalInvariants {
    let mut touched_files = Items::default();
    let mut active_goals_tasks = Items::default();
    let mut completed_tasks = Items::default();
    let mut failing_tests = Items::default();
    let mut passing_tests = Items::default();
    let mut pinned_decisions = Items::default();
    let mut user_constraints = Items::default();
    for step in steps {
        if step.is_summary {
            continue;
        }
        let text = step.text_cow();
        if step.is_user() {
            for line in text.lines() {
                let item = line
                    .trim_start()
                    .trim_start_matches(['-', '*'])
                    .trim_start();
                if let Some(task) = item.strip_prefix("[ ]") {
                    active_goals_tasks.insert(task);
                } else if let Some(task) = item
                    .strip_prefix("[x]")
                    .or_else(|| item.strip_prefix("[X]"))
                {
                    active_goals_tasks.remove(task);
                    completed_tasks.insert(task);
                }
            }
            for sentence in sentences(&text) {
                if is_constraint(sentence) {
                    user_constraints.insert(sentence);
                }
            }
        }
        if step.is_user() || step.is_agent() {
            for line in text.lines() {
                let item = line
                    .trim_start()
                    .trim_start_matches(['-', '*'])
                    .trim_start();
                if let Some(prefix) = DECISION_PREFIXES.iter().find(|prefix| {
                    item.get(..prefix.len())
                        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
                }) {
                    let rest = item[prefix.len()..].trim();
                    // Keep a canonical pin marker so `cap` still recognizes the item as
                    // explicitly pinned ([`PROTECTED_PREFIXES`]) after extraction.
                    if matches!(*prefix, "pinned:" | "[pinned]") {
                        pinned_decisions.insert(&format!("Pinned: {rest}"));
                    } else {
                        pinned_decisions.insert(rest);
                    }
                }
            }
        }
        if step.is_tool() {
            for line in text.lines() {
                match test_result(line) {
                    Some((name, false)) => {
                        passing_tests.remove(&name);
                        failing_tests.insert(&name);
                    }
                    Some((name, true)) => {
                        failing_tests.remove(&name);
                        passing_tests.insert(&name);
                    }
                    None => {}
                }
            }
        }
        for call in &step.tool_calls {
            let Ok(Value::Object(arguments)) = serde_json::from_str::<Value>(&call.arguments)
            else {
                continue;
            };
            let name = call.name.to_ascii_lowercase();
            if FILE_TOOLS.contains(&name.as_str())
                && let Some(path) = PATH_KEYS
                    .iter()
                    .find_map(|key| arguments.get(*key).and_then(Value::as_str))
            {
                touched_files.insert(path);
            }
            if let Some(items) = task_snapshot(&name, &arguments) {
                // A task-list call holds the whole list, so its open items replace the earlier ones.
                active_goals_tasks = Items::default();
                for item in items {
                    let (task, status) = match item {
                        Value::String(task) => (task.as_str(), ""),
                        Value::Object(fields) => (
                            TASK_TEXT_KEYS
                                .iter()
                                .find_map(|key| fields.get(*key).and_then(Value::as_str))
                                .unwrap_or(""),
                            fields.get("status").and_then(Value::as_str).unwrap_or(""),
                        ),
                        _ => continue,
                    };
                    if TASK_CLOSED.contains(&status.to_ascii_lowercase().as_str()) {
                        active_goals_tasks.remove(task);
                        completed_tasks.insert(task);
                    } else {
                        active_goals_tasks.insert(task);
                    }
                }
            }
        }
    }
    MechanicalInvariants {
        touched_files: touched_files.finish(),
        active_goals_tasks: active_goals_tasks.finish(),
        completed_tasks: completed_tasks.finish(),
        failing_tests: failing_tests.finish(),
        passing_tests: passing_tests.finish(),
        pinned_decisions: pinned_decisions.finish(),
        user_constraints: user_constraints.finish(),
    }
}

/// An item trimmed and clipped to [`MAX_INVARIANT_CHARS`].
fn clip(item: &str) -> String {
    let item = item.trim();
    if item.chars().count() <= MAX_INVARIANT_CHARS {
        return item.to_owned();
    }
    let mut clipped: String = item.chars().take(MAX_INVARIANT_CHARS).collect();
    clipped.push('…');
    clipped
}

/// Stable first-seen order with O(1) updates while reading a long task
/// list or test log. Reopening an item gives it a new position.
#[derive(Default)]
struct Items {
    positions: std::collections::HashMap<String, usize>,
    next: usize,
}

impl Items {
    fn insert(&mut self, value: &str) {
        let value = clip(value);
        if !value.is_empty() {
            self.positions.entry(value).or_insert(self.next);
            self.next += 1;
        }
    }

    fn remove(&mut self, value: &str) {
        self.positions.remove(&clip(value));
    }

    fn finish(self) -> Vec<String> {
        let mut items: Vec<_> = self.positions.into_iter().collect();
        items.sort_unstable_by_key(|(_, pos)| *pos);
        items.into_iter().map(|(value, _)| value).collect()
    }
}

/// The sentences of a user's text: split at line ends and at `.`, `!` or `?` followed by a space.
fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for line in text.lines() {
        let mut start = 0;
        let bytes = line.as_bytes();
        for (at, byte) in bytes.iter().enumerate() {
            if matches!(byte, b'.' | b'!' | b'?')
                && bytes.get(at + 1).is_none_or(|next| *next == b' ')
            {
                out.push(line[start..=at].trim());
                start = at + 1;
            }
        }
        out.push(line[start..].trim());
    }
    out.retain(|sentence| !sentence.is_empty());
    out
}

/// Whether a sentence holds one of [`CONSTRAINT_MARKERS`] as whole words.
fn is_constraint(sentence: &str) -> bool {
    let lower = sentence.to_lowercase().replace('’', "'");
    let words: Vec<&str> = lower
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|word| !word.is_empty())
        .collect();
    CONSTRAINT_MARKERS.iter().any(|marker| {
        let parts: Vec<&str> = marker.split(' ').collect();
        words
            .windows(parts.len())
            .any(|window| window == parts.as_slice())
    })
}

/// A test result one line of tool output reports: the test's name and whether it passed. Reads cargo's
/// `test x ... ok|FAILED`, nextest's `PASS|FAIL [ 0.01s] x`, pytest's `FAILED x` / `x PASSED` and Go's
/// `--- PASS|FAIL: x`.
fn test_result(line: &str) -> Option<(String, bool)> {
    let line = line.trim();
    if let Some(rest) = line.strip_prefix("test ")
        && let Some((name, verdict)) = rest.rsplit_once(" ... ")
    {
        return match verdict.trim() {
            "ok" => Some((name.trim().to_owned(), true)),
            "FAILED" => Some((name.trim().to_owned(), false)),
            _ => None,
        };
    }
    for (prefix, passed) in [("--- PASS:", true), ("--- FAIL:", false)] {
        if let Some(rest) = line.strip_prefix(prefix) {
            return rest
                .split_whitespace()
                .next()
                .map(|name| (name.to_owned(), passed));
        }
    }
    for (prefix, passed) in [("PASS [", true), ("FAIL [", false)] {
        if let Some(rest) = line.strip_prefix(prefix)
            && let Some((_, name)) = rest.split_once(']')
        {
            let name = name.trim();
            return (!name.is_empty()).then(|| (name.to_owned(), passed));
        }
    }
    if let Some(rest) = line.strip_prefix("FAILED ") {
        let name = rest.split(" - ").next().unwrap_or(rest).trim();
        return (!name.is_empty() && !name.contains(' ')).then(|| (name.to_owned(), false));
    }
    if let Some(name) = line.strip_suffix(" PASSED") {
        let name = name.trim();
        return (!name.is_empty() && !name.contains(' ')).then(|| (name.to_owned(), true));
    }
    None
}

/// Structured state for Anchored Iterative Summarization, persisted alongside each summary step.
///
/// Each compaction merges its delta, the steps that aged out since the last one, and that delta's
/// [`MechanicalInvariants`] into the state the previous summary carried, rather than re-summarizing prior
/// prose from scratch, so an invariant survives every later boundary until the steps resolve it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AnchoredSummary {
    pub goal: String,
    pub completed: Vec<String>,
    /// Files the session read or edited.
    pub files_modified: Vec<String>,
    pub decisions: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub workspace_ground_truth: Option<String>,
    /// Open goals and tasks.
    pub active_goals: Vec<String>,
    /// Tests whose latest result is a failure.
    pub failing_tests: Vec<String>,
    /// What the user said the work must or must not do.
    pub user_constraints: Vec<String>,
}

fn merge_unique(target: &mut Vec<String>, incoming: Vec<String>) {
    let mut seen: HashSet<_> = target.iter().cloned().collect();
    for item in incoming {
        let trimmed = item.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_owned()) {
            target.push(trimmed.to_owned());
        }
    }
}

/// Whether `item` opens with an explicit pin marker ([`PROTECTED_PREFIXES`]), after trimming and
/// an optional bullet, matched case-insensitively.
fn is_explicitly_protected(item: &str) -> bool {
    let lower = item.trim().to_ascii_lowercase();
    let lower = lower.trim_start_matches(['-', '*']).trim_start();
    PROTECTED_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

/// Drops items past [`MAX_INVARIANT_ITEMS`], protecting the earliest [`PROTECTED_FOUNDATION_ITEMS`]
/// items and explicit pinned/decision items (capped at [`MAX_PROTECTED_ITEMS`]: the foundation plus
/// the newest explicit pins). The remaining slots take the newest unprotected items. Survivors keep
/// their original order, so repeated merges never evict the protected head of the list.
fn cap(list: &mut Vec<String>) {
    if list.len() <= MAX_INVARIANT_ITEMS {
        return;
    }
    let mut protected = vec![false; list.len()];
    let foundation_count = list.len().min(PROTECTED_FOUNDATION_ITEMS);
    for slot in protected.iter_mut().take(foundation_count) {
        *slot = true;
    }
    let mut protected_count = foundation_count;
    for at in (PROTECTED_FOUNDATION_ITEMS..list.len()).rev() {
        if protected_count >= MAX_PROTECTED_ITEMS {
            break;
        }
        if is_explicitly_protected(&list[at]) {
            protected[at] = true;
            protected_count += 1;
        }
    }
    // Remaining slots take the newest unprotected items, including explicit items
    // that were not selected as protected above.
    let mut recent = vec![false; list.len()];
    let mut fill_slots = MAX_INVARIANT_ITEMS - protected_count;
    for at in (0..list.len()).rev() {
        if fill_slots == 0 {
            break;
        }
        if !protected[at] {
            recent[at] = true;
            fill_slots -= 1;
        }
    }
    let old = std::mem::take(list);
    *list = old
        .into_iter()
        .enumerate()
        .filter_map(|(at, item)| (protected[at] || recent[at]).then_some(item))
        .collect();
}

/// Bullets for `items` under `label`, or nothing when there are none.
fn bullets(out: &mut String, label: &str, items: &[String]) {
    for item in items {
        out.push_str(&format!("- {label}: {item}\n"));
    }
}

impl AnchoredSummary {
    /// Merges one delta's mechanical invariants: its touched files, decisions and constraints join the
    /// lists; a task it closed leaves the open goals for the completed ones; a test it saw pass leaves the
    /// failing tests, and a test it saw fail joins them. Each list keeps its newest [`MAX_INVARIANT_ITEMS`].
    pub fn merge_mechanical(&mut self, invariants: &MechanicalInvariants) {
        merge_unique(&mut self.files_modified, invariants.touched_files.clone());
        let completed: HashSet<_> = invariants.completed_tasks.iter().collect();
        self.active_goals.retain(|goal| !completed.contains(goal));
        merge_unique(
            &mut self.active_goals,
            invariants.active_goals_tasks.clone(),
        );
        merge_unique(&mut self.completed, invariants.completed_tasks.clone());
        let passing: HashSet<&String> = invariants.passing_tests.iter().collect();
        self.failing_tests.retain(|test| !passing.contains(test));
        merge_unique(&mut self.failing_tests, invariants.failing_tests.clone());
        merge_unique(&mut self.decisions, invariants.pinned_decisions.clone());
        merge_unique(
            &mut self.user_constraints,
            invariants.user_constraints.clone(),
        );
        for list in [
            &mut self.files_modified,
            &mut self.active_goals,
            &mut self.completed,
            &mut self.failing_tests,
            &mut self.decisions,
            &mut self.user_constraints,
        ] {
            cap(list);
        }
    }

    /// Whether the summary's Key Details must carry any mechanical facts.
    #[must_use]
    pub fn has_invariants(&self) -> bool {
        !self.files_modified.is_empty()
            || !self.decisions.is_empty()
            || !self.user_constraints.is_empty()
            || !self.active_goals.is_empty()
            || !self.failing_tests.is_empty()
    }

    /// The workspace and invariants as one labelled bullet per line.
    #[must_use]
    pub fn render_invariants(&self) -> String {
        let mut out = String::new();
        bullets(
            &mut out,
            "Workspace",
            self.workspace_ground_truth.as_slice(),
        );
        bullets(&mut out, "User constraint", &self.user_constraints);
        bullets(&mut out, "Decision", &self.decisions);
        bullets(&mut out, "Active goal", &self.active_goals);
        bullets(&mut out, "Failing test", &self.failing_tests);
        bullets(&mut out, "File", &self.files_modified);
        out
    }

    /// The state as the JSON value stored under `anchoredSummary` on a summary step.
    #[must_use]
    pub fn to_state(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// The state a summary step's `anchoredSummary` value holds; `None` when it holds none or can't be read.
    #[must_use]
    pub fn from_state(value: &Value) -> Option<Self> {
        serde_json::from_value(value.clone()).ok()
    }
}

#[cfg(test)]
#[path = "surgical_tests.rs"]
mod tests;
