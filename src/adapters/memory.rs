//! # Text memory
//!
//! A HAT index together with the text of every chunk stored in it.
//!
//! HAT stores vectors and ids only, so the text has to be kept beside the index.
//! Each chunk is added under an id that encodes the position of its text (see
//! [`text_id`]), and every search result is mapped back to text through its own id.
//! The ids are saved with the index, so the mapping still holds after the index
//! is written to a file and read back.

use crate::adapters::index::HatIndex;
use crate::core::{Id, Point};
use crate::ports::{Near, NearError};

/// First 8 bytes of every id made by [`text_id`].
const TEXT_ID_TAG: [u8; 8] = *b"ictext01";

/// The id under which the text at `position` is stored.
pub fn text_id(position: usize) -> Id {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&TEXT_ID_TAG);
    bytes[8..].copy_from_slice(&(position as u64).to_be_bytes());
    Id::from_bytes(bytes)
}

/// The text position encoded in `id`, or `None` if `id` was not made by [`text_id`].
pub fn text_position(id: &Id) -> Option<usize> {
    let bytes = id.as_bytes();
    if bytes[..8] != TEXT_ID_TAG {
        return None;
    }
    let mut position = [0u8; 8];
    position.copy_from_slice(&bytes[8..]);
    usize::try_from(u64::from_be_bytes(position)).ok()
}

/// Errors from [`TextMemory::retrieve`].
#[derive(Debug, thiserror::Error)]
pub enum MemoryError {
    #[error("{0}")]
    Near(#[from] NearError),

    #[error(
        "chunk {0} has no stored text: the index was saved before chunk ids recorded \
         the position of their text; add the texts again to a new index"
    )]
    UnknownChunk(Id),
}

/// A HAT index and the text of each chunk in it.
pub struct TextMemory {
    index: HatIndex,
    texts: Vec<String>,
}

impl TextMemory {
    /// An empty memory over `index`.
    pub fn new(index: HatIndex) -> Self {
        Self { index, texts: Vec::new() }
    }

    /// A memory from an index and its texts, as saved by an earlier session.
    pub fn from_parts(index: HatIndex, texts: Vec<String>) -> Self {
        Self { index, texts }
    }

    pub fn index(&self) -> &HatIndex {
        &self.index
    }

    pub fn index_mut(&mut self) -> &mut HatIndex {
        &mut self.index
    }

    pub fn texts(&self) -> &[String] {
        &self.texts
    }

    pub fn len(&self) -> usize {
        self.texts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.texts.is_empty()
    }

    /// Store `text` with its embedding `point`. Returns the position of the text.
    pub fn add(&mut self, point: &Point, text: &str) -> Result<usize, NearError> {
        let position = self.texts.len();
        self.index.add(text_id(position), point)?;
        self.texts.push(text.to_string());
        Ok(position)
    }

    /// The `k` stored texts closest to `query`, best first, each with its score.
    pub fn retrieve(&self, query: &Point, k: usize) -> Result<Vec<(String, f32)>, MemoryError> {
        let results = self.index.near(query, k)?;
        results
            .into_iter()
            .map(|r| {
                text_position(&r.id)
                    .and_then(|position| self.texts.get(position))
                    .map(|text| (text.clone(), r.score))
                    .ok_or(MemoryError::UnknownChunk(r.id))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIMS: usize = 8;

    fn axis(i: usize) -> Point {
        let mut dims = vec![0.0; DIMS];
        dims[i] = 1.0;
        Point::new(dims)
    }

    /// 'message 0' .. 'message 7', each on its own axis, two topics of four.
    fn filled() -> TextMemory {
        let mut memory = TextMemory::new(HatIndex::cosine(DIMS));
        for i in 0..DIMS {
            if i % 4 == 0 {
                memory.index_mut().new_document();
            }
            memory.add(&axis(i), &format!("message {}", i)).unwrap();
        }
        memory
    }

    #[test]
    fn text_id_round_trips() {
        for position in [0usize, 1, 255, 65_536, usize::MAX >> 1] {
            assert_eq!(text_position(&text_id(position)), Some(position));
        }
        assert_eq!(text_position(&Id::now()), None);
        assert_eq!(text_position(&Id::nil()), None);
    }

    #[test]
    fn retrieve_returns_the_text_of_each_result() {
        let memory = filled();
        for target in 0..DIMS {
            let results = memory.retrieve(&axis(target), 1).unwrap();
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].0, format!("message {}", target));
            assert!((results[0].1 - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn retrieve_after_save_and_load() {
        let memory = filled();
        let bytes = memory.index().to_bytes().unwrap();
        let loaded = TextMemory::from_parts(
            HatIndex::from_bytes(&bytes).unwrap(),
            memory.texts().to_vec(),
        );
        let results = loaded.retrieve(&axis(6), 1).unwrap();
        assert_eq!(results[0].0, "message 6");
    }

    #[test]
    fn retrieve_rejects_a_chunk_without_text() {
        let mut index = HatIndex::cosine(DIMS);
        index.add(Id::now(), &axis(2)).unwrap();
        let memory = TextMemory::from_parts(index, vec!["orphan".to_string()]);
        assert!(matches!(
            memory.retrieve(&axis(2), 1),
            Err(MemoryError::UnknownChunk(_))
        ));
    }
}
