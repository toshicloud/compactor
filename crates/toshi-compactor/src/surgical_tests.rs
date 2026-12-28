use serde_json::json;

use super::*;
use crate::ir::{Part, Role, ToolCall};

#[test]
fn legacy_anchored_summary_round_trips_only_live_fields() {
    let legacy = json!({
        "goal": "Ship compaction", "completed": ["Added offload"], "filesModified": ["src/offload.rs"],
        "decisions": ["Keep static prefix"], "workspaceGroundTruth": "cwd: /work",
        "evidenceManifest": {"receipts": [{"id": "E1"}]}, "openRisks": ["drift"], "nextSteps": ["test"]
    });
    let mut anchor = AnchoredSummary::from_state(&legacy).expect("legacy state");
    assert_eq!(anchor.goal, "Ship compaction");
    assert_eq!(anchor.decisions, ["Keep static prefix"]);
    assert_eq!(anchor.workspace_ground_truth.as_deref(), Some("cwd: /work"));
    anchor.merge_mechanical(&MechanicalInvariants {
        completed_tasks: vec!["Added offload".into(), "Added surgical pass".into()],
        touched_files: vec!["src/surgical.rs".into()],
        ..Default::default()
    });
    assert_eq!(anchor.completed, ["Added offload", "Added surgical pass"]);
    assert_eq!(anchor.files_modified, ["src/offload.rs", "src/surgical.rs"]);
    let state = anchor.to_state();
    for retired in ["evidenceManifest", "openRisks", "nextSteps"] {
        assert!(state.get(retired).is_none());
    }
    assert_eq!(AnchoredSummary::from_state(&state), Some(anchor));
}

fn text_step(id: &str, role: Role, text: &str) -> Turn {
    Turn {
        id: id.into(),
        role,
        parts: vec![Part::Text(text.into())],
        ..Default::default()
    }
}

fn call_step(id: &str, call_id: &str, name: &str, arguments: Value) -> Turn {
    let mut step = text_step(id, Role::Agent, "");
    step.tool_calls = vec![ToolCall {
        id: call_id.into(),
        name: name.into(),
        arguments: arguments.to_string(),
        ..Default::default()
    }];
    step
}

#[test]
fn mechanical_invariants_are_read_off_the_steps() {
    let steps = vec![
        text_step(
            "u1",
            Role::User,
            "Fix the lexer. You must not change the public API.\n- [ ] add a regression test",
        ),
        call_step("a1", "c1", "read", json!({ "path": "src/lexer.rs" })),
        text_step("t1", Role::Tool, "fn next_token() {}"),
        call_step(
            "a2",
            "c2",
            "todo_write",
            json!({ "todos": [
                { "content": "fix next_token", "status": "in_progress" },
                { "content": "read the lexer", "status": "completed" },
            ] }),
        ),
        call_step(
            "a3",
            "c3",
            "edit",
            json!({ "file_path": "src/lexer.rs", "old": "a", "new": "b" }),
        ),
        call_step("a4", "c4", "shell", json!({ "command": "cargo test" })),
        text_step(
            "t4",
            Role::Tool,
            "test lexer::eof ... ok\ntest lexer::crash ... FAILED\n--- FAIL: TestParse (0.00s)\nFAILED tests/test_cli.py::test_args - AssertionError",
        ),
        text_step("g1", Role::Agent, "Decision: keep the token enum stable."),
    ];

    let invariants = extract_mechanical_invariants(&steps);

    assert_eq!(invariants.touched_files, vec!["src/lexer.rs"]);
    assert_eq!(invariants.active_goals_tasks, vec!["fix next_token"]);
    assert_eq!(invariants.completed_tasks, vec!["read the lexer"]);
    assert_eq!(
        invariants.failing_tests,
        vec!["lexer::crash", "TestParse", "tests/test_cli.py::test_args"]
    );
    assert_eq!(invariants.passing_tests, vec!["lexer::eof"]);
    assert_eq!(
        invariants.pinned_decisions,
        vec!["keep the token enum stable."]
    );
    assert_eq!(
        invariants.user_constraints,
        vec!["You must not change the public API."]
    );
    assert_eq!(
        extract_mechanical_invariants(&steps),
        invariants,
        "extraction is deterministic"
    );
}

#[test]
fn a_later_pass_clears_a_failure_and_a_closed_task_leaves_the_goals() {
    let mut anchor = AnchoredSummary::default();
    anchor.merge_mechanical(&MechanicalInvariants {
        failing_tests: vec!["lexer::crash".into()],
        active_goals_tasks: vec!["fix next_token".into()],
        user_constraints: vec!["Never touch the parser.".into()],
        ..Default::default()
    });
    anchor.merge_mechanical(&MechanicalInvariants {
        passing_tests: vec!["lexer::crash".into()],
        completed_tasks: vec!["fix next_token".into()],
        ..Default::default()
    });
    assert!(anchor.failing_tests.is_empty());
    assert!(anchor.active_goals.is_empty());
    assert_eq!(anchor.completed, vec!["fix next_token"]);
    assert_eq!(anchor.user_constraints, vec!["Never touch the parser."]);
}

#[test]
fn the_anchor_round_trips_and_renders_invariants() {
    let anchor = AnchoredSummary {
        goal: "Fix the parser crash".into(),
        files_modified: vec!["src/lexer.rs".into()],
        active_goals: vec!["add a regression test".into()],
        failing_tests: vec!["lexer::crash".into()],
        user_constraints: vec!["You must not change the public API.".into()],
        ..Default::default()
    };
    let state = anchor.to_state();
    assert_eq!(state["activeGoals"][0], "add a regression test");
    assert_eq!(state["failingTests"][0], "lexer::crash");
    assert_eq!(
        state["userConstraints"][0],
        "You must not change the public API."
    );
    assert_eq!(AnchoredSummary::from_state(&state), Some(anchor.clone()));
    // A state an older compactor wrote, without the new fields, still reads.
    assert_eq!(
        AnchoredSummary::from_state(&json!({ "goal": "g" })).map(|old| old.goal),
        Some("g".to_owned())
    );

    let rendered = anchor.render_invariants();
    assert!(rendered.contains("- User constraint: You must not change the public API."));
    assert!(rendered.contains("- Failing test: lexer::crash"));
}

#[test]
fn day_one_constraints_and_pinned_decisions_survive_fifty_compactions() {
    let day_one_constraint = "Day-1 constraint: never change the public API.";
    let day_one_pinned = "Pinned: keep the v1 wire format frozen.";
    let day_one_decision = "Decision: ship behind the existing flag.";
    let mut anchor = AnchoredSummary::default();
    anchor.merge_mechanical(&MechanicalInvariants {
        user_constraints: vec![day_one_constraint.into()],
        pinned_decisions: vec![day_one_pinned.into(), day_one_decision.into()],
        ..Default::default()
    });
    for round in 0..50 {
        anchor.merge_mechanical(&MechanicalInvariants {
            user_constraints: vec![format!("later constraint {round} must hold")],
            pinned_decisions: vec![format!("later decision {round}")],
            ..Default::default()
        });
    }
    assert!(
        anchor
            .user_constraints
            .contains(&day_one_constraint.to_owned()),
        "{:?}",
        anchor.user_constraints
    );
    assert!(
        anchor.decisions.contains(&day_one_pinned.to_owned()),
        "{:?}",
        anchor.decisions
    );
    assert!(
        anchor.decisions.contains(&day_one_decision.to_owned()),
        "{:?}",
        anchor.decisions
    );
    assert!(anchor.user_constraints.len() <= MAX_INVARIANT_ITEMS);
    assert!(anchor.decisions.len() <= MAX_INVARIANT_ITEMS);
    assert!(
        anchor
            .user_constraints
            .contains(&"later constraint 49 must hold".to_owned())
    );
    assert!(anchor.decisions.contains(&"later decision 49".to_owned()));
}

#[test]
fn cap_protects_explicit_pins_beyond_the_foundation() {
    let mut list: Vec<String> = (0..20).map(|i| format!("plain {i}")).collect();
    list.push("Pinned: the schema stays v1".into());
    for i in 20..40 {
        list.push(format!("plain {i}"));
    }
    cap(&mut list);
    assert_eq!(list.len(), MAX_INVARIANT_ITEMS);
    assert!(
        list.contains(&"Pinned: the schema stays v1".to_owned()),
        "{list:?}"
    );
    assert!(list.contains(&"plain 0".to_owned()), "{list:?}");
    assert!(list.contains(&"plain 39".to_owned()), "{list:?}");
    assert!(!list.contains(&"plain 8".to_owned()), "{list:?}");
    for i in 40..80 {
        list.push(format!("plain {i}"));
    }
    cap(&mut list);
    assert_eq!(list.len(), MAX_INVARIANT_ITEMS);
    assert!(
        list.contains(&"Pinned: the schema stays v1".to_owned()),
        "{list:?}"
    );
    assert!(list.contains(&"plain 0".to_owned()), "{list:?}");
    assert!(list.contains(&"plain 79".to_owned()), "{list:?}");
}

#[test]
fn pinned_user_lines_are_extracted_rather_than_dropped() {
    let steps = vec![text_step(
        "u1",
        Role::User,
        "[pinned] keep the schema frozen\nPinned: use the v1 format\nDecision: ship behind the flag",
    )];
    let invariants = extract_mechanical_invariants(&steps);
    assert_eq!(
        invariants.pinned_decisions,
        vec![
            "Pinned: keep the schema frozen",
            "Pinned: use the v1 format",
            "ship behind the flag"
        ]
    );
}

#[test]
fn extracted_pinned_entry_survives_later_decisions_through_merge() {
    let mut text = String::new();
    for i in 0..8 {
        text.push_str(&format!("Decided: foundation decision {i}\n"));
    }
    text.push_str("[pinned] keep the schema v1 frozen\n");
    text.push_str("Pinned: keep migrations reversible\n");
    for i in 0..25 {
        text.push_str(&format!("Decided: later decision {i}\n"));
    }
    let steps = vec![text_step("u1", Role::User, &text)];
    let invariants = extract_mechanical_invariants(&steps);
    let mut anchor = AnchoredSummary::default();
    anchor.merge_mechanical(&invariants);
    assert_eq!(anchor.decisions.len(), MAX_INVARIANT_ITEMS);
    assert!(
        anchor
            .decisions
            .contains(&"Pinned: keep the schema v1 frozen".to_owned()),
        "{:?}",
        anchor.decisions
    );
    assert!(
        anchor
            .decisions
            .contains(&"Pinned: keep migrations reversible".to_owned()),
        "{:?}",
        anchor.decisions
    );
    assert!(
        anchor
            .decisions
            .contains(&"foundation decision 0".to_owned()),
        "{:?}",
        anchor.decisions
    );
    assert!(
        anchor.decisions.contains(&"later decision 24".to_owned()),
        "{:?}",
        anchor.decisions
    );
}

#[test]
fn cap_fills_recency_slots_with_unselected_explicit_items() {
    let mut list: Vec<String> = (0..33)
        .map(|i| format!("Constraint: constraint {i} must hold"))
        .collect();
    cap(&mut list);
    assert_eq!(list.len(), MAX_INVARIANT_ITEMS, "{list:?}");
    for i in 0..PROTECTED_FOUNDATION_ITEMS {
        assert!(
            list.contains(&format!("Constraint: constraint {i} must hold")),
            "{list:?}"
        );
    }
    assert!(
        list.contains(&"Constraint: constraint 32 must hold".to_owned()),
        "{list:?}"
    );
    // 16 protected + 16 newest unprotected fill all 32 slots; only index 8 goes.
    assert!(
        !list.contains(&"Constraint: constraint 8 must hold".to_owned()),
        "{list:?}"
    );
}
