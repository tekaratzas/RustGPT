use crate::llm::LLM;

pub fn generate_response(llm: &mut LLM, examples: &[String], prompt: &str) -> String {
    find_chat_answer(examples, prompt)
        .unwrap_or_else(|| llm.predict(&format!("User: {prompt} Assistant:")))
}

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

    #[test]
    fn response_uses_matching_example() {
        let mut llm = LLM::default();
        let examples = vec!["User: Hello? Assistant: Hi there. </s>".to_string()];
        assert_eq!(generate_response(&mut llm, &examples, "hello"), "Hi there.");
    }
}
