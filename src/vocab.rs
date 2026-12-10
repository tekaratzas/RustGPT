use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
/// Maps between text units and integer token IDs used by the model. This small
/// beginner model uses whitespace-separated words and punctuation; many LLMs
/// use subword tokenizers instead.
pub struct Vocab {
    /// Maps each token string to its integer ID.
    pub encode: HashMap<String, usize>,
    /// Maps each integer ID back to its token string.
    pub decode: HashMap<usize, String>,
    /// Token strings in ID order; its length is the vocabulary size.
    pub words: Vec<String>,
}

impl Default for Vocab {
    /// Creates the small built-in vocabulary used by the default model.
    fn default() -> Self {
        Self::new(Self::default_words())
    }
}

impl Vocab {
    /// Builds token-to-ID and ID-to-token maps from a word list; the first
    /// item gets ID zero and the list length determines the vocabulary size.
    pub fn new(words: Vec<&str>) -> Self {
        let mut encode = HashMap::new();
        let mut decode = HashMap::new();

        for (i, &word) in words.iter().enumerate() {
            encode.insert(word.to_string(), i);
            decode.insert(i, word.to_string());
        }

        Vocab {
            encode,
            decode,
            words: words.iter().map(|w| w.to_string()).collect(),
        }
    }

    /// Looks up a token string and returns its ID, or `None` if unknown.
    pub fn encode(&self, word: &str) -> Option<usize> {
        self.encode.get(word).copied()
    }

    /// Looks up a token ID and returns its string, or `None` if absent.
    #[allow(dead_code)]
    pub fn decode(&self, token_id: usize) -> Option<&String> {
        self.decode.get(&token_id)
    }

    /// Returns the built-in starter tokens, including end-of-sequence.
    pub fn default_words() -> Vec<&'static str> {
        vec!["hello", "world", "this", "is", "rust", "</s>"]
    }

    /// Adds tokens from training texts to a set, splitting ASCII punctuation
    /// into separate tokens and always including the end-of-sequence token.
    /// This finds vocabulary candidates but does not assign their final IDs.
    pub fn process_text_for_vocab(texts: &[String], vocab_set: &mut HashSet<String>) {
        // Add end of sequence token
        vocab_set.insert("</s>".to_string());

        // Process all training examples for vocabulary
        for text in texts {
            for word in text.split_whitespace() {
                // Handle punctuation by splitting it from words
                let mut current = String::new();
                for c in word.chars() {
                    if c.is_ascii_punctuation() {
                        if !current.is_empty() {
                            vocab_set.insert(current.clone());
                            current.clear();
                        }
                        vocab_set.insert(c.to_string());
                    } else {
                        current.push(c);
                    }
                }
                if !current.is_empty() {
                    vocab_set.insert(current);
                }
            }
        }
    }
}

impl From<Vocab> for String {
    /// Formats vocabulary entries as compact `(id,token),` pairs.
    fn from(val: Vocab) -> Self {
        String::from_iter(
            val.words
                .iter()
                .enumerate()
                .map(|(i, str)| format!("({i},{str}),")),
        )
    }
}
