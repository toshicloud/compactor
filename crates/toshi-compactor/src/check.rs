//! The check a summary must pass before it replaces anything: its structure, three sections in order with a
//! non-empty Overview grounded in the session's goal, and, when the anchored state carries invariants, a
//! non-empty Key Details to hold them.
//!
//! The session's original request and the invariants travel in the summary step's own state
//! ([`crate::surgical::AnchoredSummary`], whose `goal` the summary stage fills from the original
//! request), so the check no longer wants every word of the request verbatim: an Overview that shares at least
//! one content word with the goal passes, a paraphrase included, and one that shares none is off topic and is
//! rejected.

use std::collections::HashSet;

use crate::surgical::AnchoredSummary;

/// Common words of four letters or more that carry no topic, left out of the goal's content words.
const STOPWORDS: [&str; 32] = [
    "about", "after", "also", "been", "before", "being", "could", "does", "from", "have", "into",
    "just", "make", "more", "most", "only", "other", "please", "should", "some", "such", "than",
    "that", "their", "them", "then", "there", "they", "this", "were", "what", "with",
];

/// The sections a summary holds, in their order.
pub const SECTIONS: [&str; 3] = ["Overview", "Key Details & Breadcrumbs", "Current State"];

/// Why a summary was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rejected(pub String);

/// Check `summary`: exactly the three sections, once each and in order, a non-empty Overview that, when
/// `anchor`'s goal has content words ([`content_words`]), shares at least one of them, and, when `anchor`
/// carries invariants ([`AnchoredSummary::has_invariants`]), a non-empty Key Details & Breadcrumbs.
pub fn check(summary: &str, anchor: Option<&AnchoredSummary>) -> Result<(), Rejected> {
    let mut found: Vec<(usize, usize)> = Vec::new();
    let lines: Vec<&str> = summary.lines().collect();
    for (at, line) in lines.iter().enumerate() {
        if let Some(section) = section_of(line) {
            found.push((section, at));
        }
    }
    let order: Vec<usize> = found.iter().map(|(section, _)| *section).collect();
    if order != [0, 1, 2] {
        return Err(Rejected(format!(
            "the summary holds the sections {} in that order, once each",
            SECTIONS.join(", ")
        )));
    }
    let overview = lines[found[0].1 + 1..found[1].1].join("\n");
    if overview.trim().is_empty() {
        return Err(Rejected("the summary's Overview is empty".to_owned()));
    }
    if let Some(goal) = anchor.map(|anchor| anchor.goal.as_str()) {
        let said: HashSet<String> = words(&overview).collect();
        let max_said_len = said.iter().map(String::len).max().unwrap_or(0);
        let mut has_wanted = false;
        let mut matched = false;
        for raw in goal
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
        {
            // Fast path: skip huge non-matching tokens before allocating a lowercased copy
            // when another shorter word has already established `has_wanted` or when checking
            // against `said`.
            if raw.len() > max_said_len.saturating_mul(4) && has_wanted {
                continue;
            }
            let word = raw.to_lowercase();
            if word.chars().count() < 4
                || !word.chars().all(char::is_alphabetic)
                || STOPWORDS.contains(&word.as_str())
            {
                continue;
            }
            has_wanted = true;
            if said.contains(&word) {
                matched = true;
                break;
            }
        }
        if has_wanted && !matched {
            let wanted = content_words(goal);
            return Err(Rejected(format!(
                "the Overview doesn't restate the original request: it shares none of {}",
                wanted.join(", ")
            )));
        }
    }
    let details = lines[found[1].1 + 1..found[2].1].join("\n");
    if anchor.is_some_and(AnchoredSummary::has_invariants) && details.trim().is_empty() {
        return Err(Rejected(
            "the summary's Key Details & Breadcrumbs is empty, and the session carries invariants"
                .to_owned(),
        ));
    }
    Ok(())
}

/// The words of a text, lowercased, split at anything not a letter or digit.
fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
}

/// The goal's content words the Overview is grounded by: alphabetic words of four letters or more, lowercased,
/// leaving out common stopwords, once each in the order the goal has them.
#[must_use]
pub fn content_words(goal: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    words(goal)
        .filter(|word| word.chars().count() >= 4 && word.chars().all(char::is_alphabetic))
        .filter(|word| !STOPWORDS.contains(&word.as_str()))
        .filter(|word| seen.insert(word.clone()))
        .collect()
}

/// The section a heading line opens: a Markdown heading, or a line in bold, naming one of [`SECTIONS`].
fn section_of(line: &str) -> Option<usize> {
    let trimmed = line.trim();
    let heading = if let Some(rest) = trimmed.strip_prefix('#') {
        rest.trim_start_matches('#')
    } else if trimmed.starts_with("**") && trimmed.ends_with("**") && trimmed.len() > 4 {
        trimmed
    } else {
        return None;
    };
    let name = heading
        .trim()
        .trim_matches('*')
        .trim()
        .trim_end_matches(':')
        .trim();
    let name = name.to_lowercase().replace(" and ", " & ");
    SECTIONS
        .iter()
        .position(|section| section.to_lowercase() == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = "## Overview\nFix the parser crash in lexer.rs.\n## Key Details & Breadcrumbs\n- the crash is in next_token\n## Current State\nA test reproduces it.";

    fn anchored() -> AnchoredSummary {
        AnchoredSummary {
            failing_tests: vec!["lexer::crash".into()],
            ..Default::default()
        }
    }

    #[test]
    fn three_sections_in_order_pass() {
        assert_eq!(check(GOOD, None), Ok(()));
        assert_eq!(check(GOOD, Some(&anchored())), Ok(()));
    }

    #[test]
    fn a_missing_or_reordered_section_is_rejected() {
        let missing = "## Overview\nFix it.\n## Current State\nDone.";
        assert!(check(missing, None).is_err());
        let reordered =
            "## Key Details & Breadcrumbs\n- x\n## Overview\nFix it.\n## Current State\nDone.";
        assert!(check(reordered, None).is_err());
        let twice = format!("{GOOD}\n## Overview\nagain");
        assert!(check(&twice, None).is_err());
    }

    #[test]
    fn bold_and_and_spelled_headings_count() {
        let bold = "**Overview**\nFix the parser crash.\n**Key Details and Breadcrumbs**\n- x\n**Current State:**\nDone.";
        assert_eq!(check(bold, None), Ok(()));
    }

    fn goal(goal: &str) -> AnchoredSummary {
        AnchoredSummary {
            goal: goal.into(),
            ..Default::default()
        }
    }

    fn with_overview(overview: &str) -> String {
        format!(
            "## Overview\n{overview}\n## Key Details & Breadcrumbs\n- x\n## Current State\nOpen."
        )
    }

    #[test]
    fn an_overview_that_paraphrases_the_request_passes() {
        // One shared content word grounds it; the request's words aren't wanted one by one.
        let paraphrase = with_overview("Change the guard name to Fence.");
        assert_eq!(
            check(&paraphrase, Some(&goal("Rename the gate to Fence"))),
            Ok(())
        );
        let reworded = with_overview("Repair the tokenizer fault in the parser.");
        assert_eq!(
            check(&reworded, Some(&goal("Fix the parser crash in lexer.rs"))),
            Ok(())
        );
        // No goal recorded, or one without content words: nothing to ground against.
        assert_eq!(check(&reworded, Some(&anchored())), Ok(()));
        assert_eq!(check(&reworded, Some(&goal("Do it now"))), Ok(()));
    }

    #[test]
    fn an_off_topic_overview_is_rejected() {
        // Off-topic overview: shares no content words with the original request.
        let off_topic = with_overview("Modules moved and their tests were updated.");
        let rejected = check(&off_topic, Some(&goal("Rename the gate to Fence")));
        assert!(rejected.is_err_and(|Rejected(why)| why.contains("rename, gate, fence")));
        // A stopword the two share is no grounding.
        let only_stopwords = with_overview("They said that their modules moved.");
        assert!(
            check(
                &only_stopwords,
                Some(&goal("Make sure that their gate is renamed"))
            )
            .is_err()
        );
    }

    #[test]
    fn content_words_skip_short_words_stopwords_and_repeats() {
        assert_eq!(
            content_words("Rename the gate to Fence, then rename it again in lexer.rs"),
            ["rename", "gate", "fence", "again", "lexer"]
        );
    }

    #[test]
    fn an_empty_overview_is_rejected() {
        let empty = "## Overview\n\n## Key Details & Breadcrumbs\n- x\n## Current State\nDone.";
        assert!(check(empty, None).is_err());
    }

    #[test]
    fn empty_key_details_are_rejected_only_when_the_anchor_carries_invariants() {
        let bare = "## Overview\nFix it.\n## Key Details & Breadcrumbs\n\n## Current State\nDone.";
        assert_eq!(check(bare, None), Ok(()));
        assert_eq!(check(bare, Some(&AnchoredSummary::default())), Ok(()));
        let rejected = check(bare, Some(&anchored()));
        assert!(rejected.is_err_and(|Rejected(why)| why.contains("Key Details")));
    }
}
