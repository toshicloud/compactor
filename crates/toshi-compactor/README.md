# `toshi-compactor`

Pure-Rust, `#![forbid(unsafe_code)]`, zero-OS conversation compaction logic over a model- and wire-independent transcript IR (`serde` + `serde_json` only).

## Modules

- **`ir`** — Transcript IR (`Turn`, `Role`, `Part`, `ToolCall`, `ToolStatus`, `BlobInfo`, `ReasoningWeight`).
- **`range`** — Contiguous range validation (`validate_count`, `validate_turns_with_bounds`), tool call/result pairing checks, byte/token estimation, and whole-exchange shrinking (`shrink_turns`).
- **`surgical`** — Deterministic mechanical invariant extraction (`extract_mechanical_invariants`) and anchored iterative summarization state (`AnchoredSummary`, `AnchoredSummary::merge_mechanical`).
- **`prompt`** — Escaped XML-safe summarizer prompt rendering (`render`, `render_forked`, `segments`, `Ask`) and prefix-safe setting strip lists.
- **`check`** — Structural and goal-grounding summary validation (`check`, `content_words`, `SECTIONS`).
- **`path`** — Path normalization (`normalize_path`) and read/search source-span formatting (`span_target`).

## Quick Example

```rust
use toshi_compactor::check::check;
use toshi_compactor::ir::{Part, Role, Turn};
use toshi_compactor::prompt::{Ask, render};
use toshi_compactor::range::{RangeFacts, RangeKind, validate_turns_with_bounds};
use toshi_compactor::surgical::{AnchoredSummary, extract_mechanical_invariants};

let steps = vec![
    Turn {
        id: "step-1".into(),
        sequence: 1,
        role: Role::User,
        parts: vec![Part::Text("Fix the parser crash in lexer.rs. Never drop tests.".into())],
        ..Turn::default()
    },
    Turn {
        id: "step-2".into(),
        sequence: 2,
        role: Role::Agent,
        parts: vec![Part::Text("Reproduced in lexer::next_token.".into())],
        ..Turn::default()
    },
];

validate_turns_with_bounds(&steps, RangeKind::Summary, 100, 1024 * 1024, |_| {
    Ok(RangeFacts { serialized_bytes: 64, ..RangeFacts::default() })
})
.unwrap();

let inv = extract_mechanical_invariants(&steps);
let mut anchor = AnchoredSummary {
    goal: "Fix the parser crash in lexer.rs".into(),
    ..AnchoredSummary::default()
};
anchor.merge_mechanical(&inv);
let rendered_invariants = anchor.render_invariants();

let prompt = render(&Ask {
    steps: &steps,
    first: "step-1",
    last: "step-2",
    history: "session journal",
    focus: "preserve constraints",
    original: Some("Fix the parser crash in lexer.rs"),
    anchor: None,
    invariants: &rendered_invariants,
    budget: 800,
});
assert!(prompt.contains("<conversation>"));

let summary = "## Overview\nFix the parser crash in lexer.rs.\n## Key Details & Breadcrumbs\n- Never drop tests.\n## Current State\nReproduced.";
assert!(check(summary, Some(&anchor)).is_ok());
```

## License

Dual-licensed under Apache-2.0 or MIT.
