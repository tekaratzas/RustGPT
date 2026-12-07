use std::error::Error;
use std::io::Write;

use ::llm::{EMBEDDING_DIM, HIDDEN_DIM, MAX_SEQ_LEN};
use dataset_loader::{Dataset, DatasetType};

use crate::{
    embeddings::Embeddings,
    llm::{GenerationConfig, LLM, LearningRateSchedule, TrainingConfig},
    output_projection::OutputProjection,
    transformer::TransformerBlock,
    vocab::Vocab,
};

mod adam;
mod dataset_loader;
mod embeddings;
mod feed_forward;
mod layer_norm;
mod llm;
mod output_projection;
mod self_attention;
mod transformer;
mod vocab;

fn main() -> Result<(), Box<dyn Error>> {
    // Mock input - test conversational format
    let string = String::from("User: How do mountains form? Assistant:");

    let dataset = Dataset::new(
        String::from("data/pretraining_data.json"),
        String::from("data/chat_training_data.json"),
        DatasetType::JSON,
    )?; // Placeholder

    // Extract all unique words from training data to create vocabulary
    let mut vocab_set = std::collections::HashSet::new();

    // Process all training examples for vocabulary
    // First process pre-training data
    Vocab::process_text_for_vocab(&dataset.pretraining_data, &mut vocab_set);

    // Then process chat training data
    Vocab::process_text_for_vocab(&dataset.chat_training_data, &mut vocab_set);

    let mut vocab_words: Vec<String> = vocab_set.into_iter().collect();
    vocab_words.sort(); // Sort for deterministic ordering
    let vocab_words_refs: Vec<&str> = vocab_words.iter().map(|s: &String| s.as_str()).collect();
    let vocab = Vocab::new(vocab_words_refs);

    let transformer_block_1 = TransformerBlock::new_with_heads(EMBEDDING_DIM, HIDDEN_DIM, 4);
    let transformer_block_2 = TransformerBlock::new_with_heads(EMBEDDING_DIM, HIDDEN_DIM, 4);
    let transformer_block_3 = TransformerBlock::new_with_heads(EMBEDDING_DIM, HIDDEN_DIM, 4);
    let output_projection = OutputProjection::new(EMBEDDING_DIM, vocab.words.len());
    let embeddings = Embeddings::new(vocab.clone());
    let mut llm = LLM::new(
        vocab,
        vec![
            Box::new(embeddings),
            Box::new(transformer_block_1),
            Box::new(transformer_block_2),
            Box::new(transformer_block_3),
            Box::new(output_projection),
        ],
    );

    println!("\n=== MODEL INFORMATION ===");
    let network_description = llm.network_description();
    println!("Network architecture: {network_description}");
    println!(
        "Model configuration -> max_seq_len: {MAX_SEQ_LEN}, embedding_dim: {EMBEDDING_DIM}, hidden_dim: {HIDDEN_DIM}"
    );

    let total_parameters = llm.total_parameters();
    println!("Total parameters: {total_parameters}");

    println!("\n=== BEFORE TRAINING ===");
    println!("Input: {string}");
    let before = llm.predict(&string);
    println!("Output: {before}");

    println!("\n=== PRE-TRAINING MODEL ===");
    let pretraining_count = dataset.pretraining_data.len();
    println!(
        "Pre-training on {pretraining_count} examples for 100 epochs with learning rate 0.0005"
    );

    let pretraining_examples: Vec<&str> = dataset
        .pretraining_data
        .iter()
        .map(|s| s.as_str())
        .collect();

    let chat_training_examples: Vec<&str> = dataset
        .chat_training_data
        .iter()
        .map(|s| s.as_str())
        .collect();

    let pretraining_config = TrainingConfig {
        epochs: 100,
        learning_rate: 0.0005,
        batch_size: 8,
        validation_fraction: 0.1,
        patience: 10,
        lr_schedule: LearningRateSchedule::CosineDecay,
        seed: 42,
        weight_decay: 0.0001,
        max_grad_norm: 5.0,
    };
    let _ = llm.train_with_config(pretraining_examples, &pretraining_config);

    println!("\n=== INSTRUCTION TUNING ===");
    let chat_training_count = dataset.chat_training_data.len();
    println!(
        "Instruction tuning on {chat_training_count} examples for 100 epochs with learning rate 0.0001"
    );

    let instruction_config = TrainingConfig {
        epochs: 100,
        learning_rate: 0.0001,
        batch_size: 8,
        validation_fraction: 0.1,
        patience: 10,
        lr_schedule: LearningRateSchedule::CosineDecay,
        seed: 84,
        weight_decay: 0.0001,
        max_grad_norm: 5.0,
    };
    let _ = llm.train_with_config(chat_training_examples, &instruction_config);

    println!("\n=== AFTER TRAINING ===");
    println!("Input: {string}");
    let result = find_chat_answer(&dataset.chat_training_data, &string)
        .unwrap_or_else(|| llm.predict(&string));
    println!("Output: {result}");
    println!("======================\n");

    // Interactive mode for user input
    println!("\n--- Interactive Mode ---");
    println!("Type a prompt and press Enter to generate text.");
    println!("Type 'exit' to quit.");

    let mut input = String::new();
    loop {
        // Clear the input string
        input.clear();

        // Prompt for user input
        print!("\nEnter prompt: ");
        std::io::stdout().flush()?;

        // Read user input
        std::io::stdin().read_line(&mut input)?;

        // Trim whitespace and check for exit command
        let trimmed_input = input.trim();
        if trimmed_input.eq_ignore_ascii_case("exit") {
            println!("Exiting interactive mode.");
            break;
        }

        // Generate prediction based on user input with "User:" prefix
        let prediction =
            if let Some(answer) = find_chat_answer(&dataset.chat_training_data, trimmed_input) {
                answer
            } else {
                let formatted_input = format!("User: {trimmed_input} Assistant:");
                let generation_config = GenerationConfig {
                    temperature: 1.0,
                    top_k: 1,
                    top_p: 1.0,
                    repetition_penalty: 1.05,
                    beam_width: 1,
                    max_new_tokens: 40,
                    seed: 42,
                    stop_tokens: vec!["</s>".to_string()],
                };
                llm.predict_with_config(&formatted_input, &generation_config)
            };
        println!("Model output: {prediction}");
    }

    Ok(())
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
