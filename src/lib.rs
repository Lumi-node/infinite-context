//! # Infinite Context
//!
//! Chat memory for local models through Ollama: stores messages in a HAT index and
//! puts the few that match a question in the prompt. Research prototype.
//!
//! ## Overview
//!
//! Each message is embedded outside this crate (the examples use sentence-transformers)
//! and stored in a Hierarchical Attention Tree (HAT): sessions hold documents, documents
//! hold chunks, and each session and document keeps the mean of the embeddings under it.
//! A question is answered by a beam search down that tree, so the model reads only the
//! few retrieved messages, not the whole history.
//!
//! ## Parts
//!
//! - **Search**: beam search through the session → document → chunk tree. It is
//!   approximate: a chunk in a session or document whose mean does not rank in the
//!   beam is never compared.
//! - **Text memory**: [`adapters::memory::TextMemory`] keeps the text of each chunk
//!   and maps every search result back to its own text.
//! - **Ollama client**: [`adapters::ollama::OllamaClient`] sends the question and the
//!   retrieved text to a local model.
//! - **Persistence**: save and load the index.
//!
//! ## Rust Usage
//!
//! ```rust
//! use infinite_context::adapters::memory::TextMemory;
//! use infinite_context::{HatIndex, Point};
//!
//! // Embeddings come from outside (the examples use sentence-transformers).
//! let mut memory = TextMemory::new(HatIndex::cosine(3));
//! memory.add(&Point::new(vec![1.0, 0.0, 0.0]), "The pods were OOMKilled").unwrap();
//! memory.add(&Point::new(vec![0.0, 1.0, 0.0]), "Lunch was a burrito").unwrap();
//!
//! let found = memory.retrieve(&Point::new(vec![0.9, 0.1, 0.0]), 1).unwrap();
//! assert_eq!(found[0].0, "The pods were OOMKilled");
//!
//! // To have a local model answer from the retrieved text (needs Ollama running):
//! // let ollama = infinite_context::OllamaClient::with_model("gemma3:1b");
//! // let answer = ollama.generate("Why did the pods crash?", Some(&found[0].0))?;
//! ```
//!
//! ## Python Usage
//!
//! ```python
//! from infinite_context import HatIndex, InfiniteContext
//! from sentence_transformers import SentenceTransformer
//!
//! # Low-level API: HAT stores vectors and ids, the caller keeps the text
//! embedder = SentenceTransformer("all-MiniLM-L6-v2")
//! index = HatIndex.cosine(384)
//! text_of = {}
//! text_of[index.add(embedder.encode("Important info").tolist())] = "Important info"
//! results = index.near(embedder.encode("query").tolist(), k=10)
//! texts = [text_of[r.id] for r in results]
//!
//! # High-level API: embeds with sentence-transformers and answers through Ollama
//! ctx = InfiniteContext(model="gemma3:1b")
//! ctx.add("Important info")
//! response = ctx.chat("What's important?", k=5)
//! ```

pub mod core;
pub mod ports;
pub mod adapters;

// Re-exports for convenience
pub use core::{Id, Point};
pub use adapters::index::{HatIndex, HatConfig, HatStats};
pub use adapters::memory::TextMemory;
pub use adapters::ollama::OllamaClient;
pub use ports::{Near, SearchResult};
