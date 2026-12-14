//! Adapters - Swappable implementations of port interfaces

pub mod index;
pub mod memory;

#[cfg(feature = "python")]
pub mod python;

pub mod ollama;
