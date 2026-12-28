#![forbid(unsafe_code)]
#![cfg_attr(doctest, doc = include_str!("../README.md"))]

//! Conversation compaction over a model-independent transcript. Callers supply
//! wire sizes, tool-output slicing and reasoning weights at the adapter boundary.

pub mod check;
pub mod ir;
pub mod path;
pub mod prompt;
pub mod range;
pub mod surgical;
