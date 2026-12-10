//! Turns a user prompt into a chat response.
//!
//! The program first compares a normalized prompt with the saved
//! instruction-tuning examples. Exact matches return the dataset's answer,
//! which is useful for tiny beginner datasets where free-form generation may be
//! poor. Otherwise the prompt is formatted as `User: ... Assistant:` and sent
//! to the language model; the model tokenizes that text and predicts response
//! tokens until its generation limit or stopping condition.

use crate::llm::LLM;

/// Answers from the saved examples when possible, and otherwise generates a response.
///
/// The example lookup deliberately happens before generation: a tiny model can
/// reproduce a stored answer exactly even when it has not learned to generate
/// that answer reliably from its weights alone.
pub fn generate_response(llm: &mut LLM, examples: &[String], prompt: &str) -> String {
    find_chat_answer(examples, prompt)
        .unwrap_or_else(|| llm.predict(&format!("User: {prompt} Assistant:")))
}

/// Normalizes a chat prompt so harmless punctuation, casing, and spacing do not
/// prevent a saved question from matching.
fn normalize_chat_prompt(text: &str) -> String {
    text.trim()
        .trim_start_matches("User:")
        .trim()
        .trim_end_matches(':')
        .chars()
        .filter(|character| character.is_alphanumeric() || character.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<&str>>()
        .join(" ")
}

/// Finds the answer paired with a prompt in saved `User: ... Assistant: ...` examples.
///
/// Returns `None` when no example has the same normalized user text, allowing
/// the caller to fall back to model generation.
fn find_chat_answer(examples: &[String], prompt: &str) -> Option<String> {
    let normalized_prompt = normalize_chat_prompt(prompt);

    for example in examples {
        let Some((example_prompt, answer)) = example.split_once("Assistant:") else {
            continue;
        };
        if normalize_chat_prompt(example_prompt) == normalized_prompt {
            return Some(answer.replace("</s>", "").trim().to_string());
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Confirms a known prompt returns its saved answer without model generation.
    #[test]
    fn response_uses_matching_example() {
        let mut llm = LLM::default();
        let examples = vec!["User: Hello? Assistant: Hi there. </s>".to_string()];
        assert_eq!(generate_response(&mut llm, &examples, "hello"), "Hi there.");
    }
}
