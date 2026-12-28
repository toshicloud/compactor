//! Paths for worktree moves and source spans for masked observation references.

use serde_json::Value;

/// `path` with `\` as `/`, `.` segments and doubled slashes dropped, and `..` folded where it can be.
#[must_use]
pub fn normalize_path(path: &str) -> String {
    let path = path.trim().replace('\\', "/");
    let absolute = path.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for segment in path.split('/') {
        match segment {
            "" | "." => {}
            ".." if parts.last().is_some_and(|last| *last != "..") => {
                parts.pop();
            }
            ".." if absolute => {}
            other => parts.push(other),
        }
    }
    let joined = parts.join("/");
    if absolute {
        format!("/{joined}")
    } else {
        joined
    }
}

/// Append only lines actually shown. Search limits count hits, not lines.
#[must_use]
pub fn span_target(tool: &str, target: &str, arguments: &str, output: &str) -> String {
    let span = match tool {
        "read" => span_from_header(output).or_else(|| {
            let args = serde_json::from_str::<Value>(arguments).ok()?;
            span_from_arguments(args.as_object()?, output)
        }),
        "code_search" => span_from_hit(output),
        _ => None,
    };
    match span {
        Some((start, end)) => format!("{target}:{start}-{end}"),
        None => target.to_owned(),
    }
}

fn as_line(value: &Value) -> Option<usize> {
    match value {
        Value::Number(n) => n.as_u64().and_then(|n| usize::try_from(n).ok()),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// The span a read's arguments asked for, its end cut to the lines `text` returned; `None` when it returned none.
fn span_from_arguments(map: &serde_json::Map<String, Value>, text: &str) -> Option<(usize, usize)> {
    let returned = text.lines().count();
    let shown = |start: usize, end: usize| {
        let start = start.max(1);
        (returned > 0).then(|| {
            (
                start,
                end.max(start).min(start.saturating_add(returned - 1)),
            )
        })
    };
    let line = |key: &str| map.get(key).and_then(as_line);
    for (start, end) in [("start_line", "end_line"), ("startLine", "endLine")] {
        if let (Some(start), Some(end)) = (line(start), line(end)) {
            return shown(start.min(end), start.max(end));
        }
    }
    match map.get("line_range").or_else(|| map.get("lineRange")) {
        Some(Value::String(range)) => return parse_range(range).and_then(|(a, b)| shown(a, b)),
        Some(Value::Array(items)) if items.len() == 2 => {
            if let (Some(a), Some(b)) = (as_line(&items[0]), as_line(&items[1])) {
                return shown(a.min(b), a.max(b));
            }
        }
        _ => {}
    }
    match (line("offset"), line("limit")) {
        (Some(offset), Some(limit)) if limit > 0 => {
            shown(offset, offset.max(1).saturating_add(limit - 1))
        }
        (Some(offset), None) => shown(offset, usize::MAX),
        (None, Some(limit)) if limit > 0 => shown(1, limit),
        _ => None,
    }
}

/// The first `path:A-B` hit in a code search's result.
fn span_from_hit(text: &str) -> Option<(usize, usize)> {
    text.lines().find_map(|line| {
        line.match_indices(':')
            .filter(|(at, _)| {
                line[..*at]
                    .chars()
                    .next_back()
                    .is_some_and(|c| !c.is_whitespace())
            })
            .find_map(|(at, _)| {
                let rest = &line[at + 1..];
                rest.starts_with(|c: char| c.is_ascii_digit())
                    .then(|| parse_range(rest))
                    .flatten()
            })
    })
}

/// A `lines A-B` (or `A..=B`, `A..B`, `A to B`) range on the first non-blank line of `text`.
fn span_from_header(text: &str) -> Option<(usize, usize)> {
    let first = text.lines().find(|l| !l.trim().is_empty())?;
    if first.len() > 200 {
        return None;
    }
    let lower = first.to_ascii_lowercase();
    let mut from = 0;
    while let Some(at) = lower[from..].find("line") {
        from += at + 4;
        let rest = &lower[from..];
        let rest = rest.strip_prefix('s').unwrap_or(rest);
        if let Some(span) = parse_range(rest.trim_start_matches([' ', ':', '='])) {
            return Some(span);
        }
    }
    None
}

/// `A-B`, `A..=B`, `A..B`, `A–B` or `A to B` at the start of `text`.
fn parse_range(text: &str) -> Option<(usize, usize)> {
    let text = text.trim_start();
    let digits = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    let start: usize = text[..digits].parse().ok()?;
    let rest = text[digits..].trim_start();
    let rest = ["..=", "..", "-", "–", "to "]
        .iter()
        .find_map(|sep| rest.strip_prefix(sep))?
        .trim_start();
    let digits = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    let end: usize = rest[..digits].parse().ok()?;
    (start <= end).then_some((start, end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_fold_dots_without_escaping_the_root() {
        assert_eq!(normalize_path(r" ./src\\a/../lib.rs "), "src/lib.rs");
        assert_eq!(normalize_path("/a/../../b"), "/b");
        assert_eq!(normalize_path("../../a/../b"), "../../b");
    }

    #[test]
    fn spans_are_what_the_result_showed_never_a_search_hit_count() {
        let search = |text| span_target("code_search", "Parser", r#"{"limit":20}"#, text);
        assert_eq!(search("src/lib.rs:42-58: struct Parser {"), "Parser:42-58");
        assert_eq!(search("src/lib.rs:42: struct Parser {"), "Parser");
        let read = |args| span_target("read", "a", args, "a\nb\nc\nd\ne\n");
        assert_eq!(read(r#"{"offset":10,"limit":76}"#), "a:10-14");
        assert_eq!(read(r#"{"limit":2000}"#), "a:1-5");
        assert_eq!(read(r#"{"startLine":"7","endLine":4}"#), "a:4-7");
        assert_eq!(read(r#"{"line_range":[9,12]}"#), "a:9-12");
        assert_eq!(
            span_target("read", "a", r#"{"offset":1}"#, "lines 3-7 of 7\nc\n"),
            "a:3-7"
        );
    }
}
