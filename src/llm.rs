use ndarray::{Array1, Array2, s};
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use serde::{Deserialize, Serialize};

use crate::{
    EMBEDDING_DIM, Embeddings, HIDDEN_DIM, MAX_SEQ_LEN, Vocab, output_projection::OutputProjection,
    transformer::TransformerBlock,
};
pub trait Layer {
    fn layer_type(&self) -> &str;

    fn forward(&mut self, input: &Array2<f32>) -> Array2<f32>;

    fn backward(&mut self, grads: &Array2<f32>, lr: f32) -> Array2<f32>;

    fn parameters(&self) -> usize;

    fn set_weight_decay(&mut self, _weight_decay: f32) {}

    fn export_checkpoint(&self) -> Result<LayerCheckpoint, String> {
        Err(format!(
            "Checkpoint export unsupported by {}",
            self.layer_type()
        ))
    }

    #[allow(dead_code)]
    fn restore_checkpoint(&mut self, _checkpoint: &LayerCheckpoint) -> Result<(), String> {
        Err(format!(
            "Checkpoint restore unsupported by {}",
            self.layer_type()
        ))
    }
}

#[allow(clippy::upper_case_acronyms)]
pub struct LLM {
    pub vocab: Vocab,
    pub network: Vec<Box<dyn Layer>>,
}

impl Default for LLM {
    fn default() -> Self {
        let transformer_block = TransformerBlock::new(EMBEDDING_DIM, HIDDEN_DIM);
        let output_projection = OutputProjection::new(EMBEDDING_DIM, Vocab::default_words().len());
        Self {
            vocab: Vocab::default(),
            network: vec![
                Box::new(Embeddings::default()),
                Box::new(transformer_block),
                Box::new(output_projection),
            ],
        }
    }
}

impl LLM {
    pub fn new(vocab: Vocab, network: Vec<Box<dyn Layer>>) -> Self {
        Self { vocab, network }
    }
}

impl LLM {
    pub fn network_description(&self) -> String {
        self.network
            .iter()
            .map(|layer| layer.layer_type())
            .collect::<Vec<&str>>()
            .join(", ")
    }

    pub fn total_parameters(&self) -> usize {
        // Sum the parameters across all layers in the network
        self.network
            .iter()
            .map(|layer| layer.parameters())
            .sum::<usize>()
    }

    pub fn predict(&mut self, text: &str) -> String {
        self.predict_with_config(text, &GenerationConfig::default())
    }

    pub fn predict_with_config(&mut self, text: &str, config: &GenerationConfig) -> String {
        let output_tokens = if config.beam_width > 1 {
            self.beam_search(text, config)
        } else {
            self.forward(text, config)
        };

        output_tokens
            .iter()
            .filter_map(|token| self.vocab.decode.get(token).cloned())
            .collect::<Vec<String>>()
            .join(" ")
    }

    #[allow(dead_code)]
    pub fn predict_batch(&mut self, texts: &[&str], config: &GenerationConfig) -> Vec<String> {
        texts
            .iter()
            .enumerate()
            .map(|(index, text)| {
                let mut prompt_config = config.clone();
                prompt_config.seed = config.seed.wrapping_add(index as u64);
                self.predict_with_config(text, &prompt_config)
            })
            .collect()
    }

    fn forward(&mut self, text: &str, config: &GenerationConfig) -> Vec<usize> {
        let mut tokenized = self.tokenize(text);
        let mut output_tokens: Vec<usize> = Vec::new();

        if tokenized.is_empty() {
            return output_tokens;
        }

        if tokenized.len() >= MAX_SEQ_LEN {
            tokenized = tokenized.split_off(tokenized.len() - (MAX_SEQ_LEN - 1));
        }

        let stop_ids = self.stop_token_ids(config);
        let max_new = config
            .max_new_tokens
            .min(MAX_SEQ_LEN.saturating_sub(tokenized.len()));
        let mut rng = StdRng::seed_from_u64(config.seed);

        for _ in 0..max_new {
            if tokenized.len() >= MAX_SEQ_LEN {
                break;
            }

            let mut input = Array2::zeros((1, tokenized.len()));
            input.row_mut(0).assign(
                &tokenized
                    .iter()
                    .map(|&token| token as f32)
                    .collect::<Array1<f32>>(),
            );

            for layer in &mut self.network {
                input = layer.forward(&input);
            }

            if input.shape()[0] == 0 || input.shape()[1] == 0 {
                break;
            }

            let logits = input.row(input.shape()[0] - 1).to_owned();
            let next_token = self.sample_next(&logits, &output_tokens, config, &mut rng);

            if stop_ids.contains(&next_token) {
                break;
            }

            output_tokens.push(next_token);
            tokenized.push(next_token);
        }

        output_tokens
    }

    #[allow(dead_code)]
    pub fn train(&mut self, data: Vec<&str>, epochs: usize, lr: f32) {
        let config = TrainingConfig::new(epochs, lr);
        let _ = self.train_with_config(data, &config);
    }

    pub fn train_with_config(
        &mut self,
        data: Vec<&str>,
        config: &TrainingConfig,
    ) -> Vec<TrainingMetrics> {
        if data.is_empty() || config.epochs == 0 {
            return Vec::new();
        }

        let mut indices: Vec<usize> = (0..data.len()).collect();
        let validation_size = if data.len() < 2 {
            0
        } else {
            ((data.len() as f32 * config.validation_fraction).floor() as usize)
                .clamp(1, data.len() - 1)
        };
        let mut rng = StdRng::seed_from_u64(config.seed);
        indices.shuffle(&mut rng);

        let (validation_indices, training_indices) = indices.split_at(validation_size);
        let mut training_indices = training_indices.to_vec();
        let validation_indices = validation_indices.to_vec();

        let mut history = Vec::new();
        let mut best_validation_loss = f32::INFINITY;
        let mut epochs_without_improvement = 0;

        for epoch in 0..config.epochs {
            training_indices.shuffle(&mut rng);
            let learning_rate = match config.lr_schedule {
                LearningRateSchedule::Constant => config.learning_rate,
                LearningRateSchedule::StepDecay { step_size, gamma } => {
                    config.learning_rate * gamma.powi((epoch / step_size.max(1)) as i32)
                }
                LearningRateSchedule::CosineDecay => {
                    let progress = if config.epochs <= 1 {
                        0.0
                    } else {
                        epoch as f32 / (config.epochs - 1) as f32
                    };
                    config.learning_rate * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos())
                }
            };

            // Apply weight decay to all layers
            for layer in &mut self.network {
                layer.set_weight_decay(config.weight_decay);
            }

            let mut train_loss = 0.0;
            let mut train_accuracy = 0.0;
            let mut train_tokens = 0;

            for batch in training_indices.chunks(config.batch_size.max(1)) {
                for &row_index in batch {
                    let Some((training_row, target_row_start, target_ids)) =
                        self.prepare_training_parts(data[row_index])
                    else {
                        continue;
                    };

                    let input_ids = &training_row[..training_row.len() - 1];

                    let mut input = Array2::zeros((1, input_ids.len()));
                    input.row_mut(0).assign(
                        &input_ids
                            .iter()
                            .map(|&token| token as f32)
                            .collect::<Array1<f32>>(),
                    );

                    for layer in &mut self.network {
                        input = layer.forward(&input);
                    }

                    let probs = Self::softmax(&input);
                    if target_row_start + target_ids.len() > probs.shape()[0] {
                        continue;
                    }

                    let answer_probs = probs
                        .slice(s![
                            target_row_start..target_row_start + target_ids.len(),
                            ..
                        ])
                        .to_owned();

                    train_loss += Self::cross_entropy_loss_step(&answer_probs, &target_ids);
                    let predictions = Self::greedy_decode(&answer_probs);
                    for (&prediction, &target) in predictions.iter().zip(target_ids.iter()) {
                        if prediction == target {
                            train_accuracy += 1.0;
                        }
                        train_tokens += 1;
                    }

                    let Some(answer_grads) =
                        Self::compute_gradients_step(&answer_probs, &target_ids)
                    else {
                        continue;
                    };
                    let mut grads_output = Array2::zeros(probs.dim());
                    grads_output
                        .slice_mut(s![
                            target_row_start..target_row_start + target_ids.len(),
                            ..
                        ])
                        .assign(&answer_grads);
                    Self::clip_gradients(&mut grads_output, config.max_grad_norm);
                    for layer in self.network.iter_mut().rev() {
                        grads_output = layer.backward(&grads_output, learning_rate);
                    }
                }
            }

            let train_examples = training_indices.len().max(1) as f32;
            train_loss /= train_examples;
            train_accuracy = if train_tokens == 0 {
                0.0
            } else {
                train_accuracy / train_tokens as f32
            };

            let (validation_loss, validation_accuracy) =
                self.evaluate_indices(&data, &validation_indices);

            let train_perplexity = train_loss.max(1e-15).exp();
            let validation_perplexity = validation_loss.max(1e-15).exp();
            let metrics = TrainingMetrics {
                epoch,
                learning_rate,
                train_loss,
                train_accuracy,
                train_perplexity,
                validation_loss,
                validation_accuracy,
                validation_perplexity,
            };
            history.push(metrics);

            println!(
                "Epoch {epoch}: LR={learning_rate:.6}, train_loss={train_loss:.4}, train_ppl={train_perplexity:.4}, val_loss={validation_loss:.4}, val_acc={validation_accuracy:.4}"
            );

            if validation_loss < best_validation_loss {
                best_validation_loss = validation_loss;
                epochs_without_improvement = 0;
            } else {
                epochs_without_improvement += 1;
                if config.patience > 0 && epochs_without_improvement >= config.patience {
                    println!("Early stopping at epoch {epoch}");
                    break;
                }
            }
        }

        history
    }

    fn prepare_training_parts(&self, text: &str) -> Option<(Vec<usize>, usize, Vec<usize>)> {
        let mut row = self.tokenize(text);
        if row.len() < 2 {
            return None;
        }
        if row.len() > MAX_SEQ_LEN {
            row = row[row.len() - MAX_SEQ_LEN..].to_vec();
        }

        if let Some(marker_index) = text.find("Assistant:") {
            let prefix_text = &text[..marker_index + "Assistant:".len()];
            let prefix_len = self.tokenize(prefix_text).len();
            if prefix_len > 0 && prefix_len < row.len() {
                let target_ids = row[prefix_len..].to_vec();
                if !target_ids.is_empty() {
                    return Some((row, prefix_len.saturating_sub(1), target_ids));
                }
            }
        }

        let target_ids = row[1..].to_vec();
        (!target_ids.is_empty()).then_some((row, 0, target_ids))
    }

    fn evaluate_indices(&mut self, data: &[&str], indices: &[usize]) -> (f32, f32) {
        if indices.is_empty() {
            return (0.0, 0.0);
        }

        let mut loss = 0.0;
        let mut correct = 0;
        let mut tokens = 0;

        for &row_index in indices {
            let Some((row, target_row_start, targets)) =
                self.prepare_training_parts(data[row_index])
            else {
                continue;
            };

            let input_ids = &row[..row.len() - 1];
            let mut input = Array2::zeros((1, input_ids.len()));
            input.row_mut(0).assign(
                &input_ids
                    .iter()
                    .map(|&token| token as f32)
                    .collect::<Array1<f32>>(),
            );
            for layer in &mut self.network {
                input = layer.forward(&input);
            }

            let probs = Self::softmax(&input);
            if target_row_start + targets.len() > probs.shape()[0] {
                continue;
            }
            let answer_probs = probs
                .slice(s![target_row_start..target_row_start + targets.len(), ..])
                .to_owned();
            loss += Self::cross_entropy_loss_step(&answer_probs, &targets);
            for (&prediction, &target) in Self::greedy_decode(&answer_probs)
                .iter()
                .zip(targets.iter())
            {
                if prediction == target {
                    correct += 1;
                }
                tokens += 1;
            }
        }

        let evaluated = indices.len().max(1) as f32;
        (
            loss / evaluated,
            if tokens == 0 {
                0.0
            } else {
                correct as f32 / tokens as f32
            },
        )
    }

    pub fn tokenize(&self, text: &str) -> Vec<usize> {
        let mut tokens = Vec::new();
        for word in text.split_whitespace() {
            if word == "</s>" {
                if let Some(token_id) = self.vocab.encode(word) {
                    tokens.push(token_id);
                }
                continue;
            }

            let mut current_word = String::new();
            for c in word.chars() {
                if c.is_ascii_punctuation() {
                    if !current_word.is_empty() {
                        if let Some(token_id) = self.vocab.encode(&current_word) {
                            tokens.push(token_id);
                        }
                        current_word.clear();
                    }
                    if let Some(token_id) = self.vocab.encode(&c.to_string()) {
                        tokens.push(token_id);
                    }
                } else {
                    current_word.push(c);
                }
            }
            if !current_word.is_empty() {
                if let Some(token_id) = self.vocab.encode(&current_word) {
                    tokens.push(token_id);
                }
            }
        }
        tokens
    }

    fn softmax(logits: &Array2<f32>) -> Array2<f32> {
        let mut result = logits.clone();
        for mut row in result.rows_mut() {
            let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if max_val == f32::NEG_INFINITY {
                continue;
            }
            let exp_values: Vec<f32> = row.iter().map(|&x| (x - max_val).exp()).collect();
            let sum_exp: f32 = exp_values.iter().sum();
            if sum_exp == 0.0 {
                continue;
            }
            for (i, &exp_val) in exp_values.iter().enumerate() {
                row[i] = exp_val / sum_exp;
            }
        }
        result
    }

    fn greedy_decode(probs: &Array2<f32>) -> Vec<usize> {
        probs
            .rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .fold((0, f32::NEG_INFINITY), |best, (index, &prob)| {
                        if prob > best.1 { (index, prob) } else { best }
                    })
                    .0
            })
            .collect()
    }

    fn cross_entropy_loss_step(probs: &Array2<f32>, target: &[usize]) -> f32 {
        if probs.shape()[0] != target.len() || probs.shape()[1] == 0 {
            return 0.0;
        }
        let mut loss = 0.0;
        let mut valid_targets = 0;
        for (row_idx, &target_idx) in target.iter().enumerate() {
            if target_idx >= probs.shape()[1] {
                continue;
            }
            loss -= probs[[row_idx, target_idx]].max(1e-15).ln();
            valid_targets += 1;
        }
        if valid_targets == 0 {
            0.0
        } else {
            loss / valid_targets as f32
        }
    }

    fn compute_gradients_step(probs: &Array2<f32>, target: &[usize]) -> Option<Array2<f32>> {
        if probs.shape()[0] != target.len() || probs.shape()[1] == 0 {
            return None;
        }
        let mut grads = probs.clone();
        let mut valid_targets = 0;
        for (row_idx, &target_idx) in target.iter().enumerate() {
            if target_idx >= grads.shape()[1] {
                continue;
            }
            grads[[row_idx, target_idx]] -= 1.0;
            valid_targets += 1;
        }
        if valid_targets == 0 {
            return None;
        }
        grads.mapv_inplace(|grad| grad / valid_targets as f32);
        Some(grads)
    }

    fn clip_gradients(grads: &mut Array2<f32>, max_norm: f32) {
        let norm = grads.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if max_norm > 0.0 && norm > max_norm {
            let scale = max_norm / norm;
            grads.mapv_inplace(|x| x * scale);
        }
    }

    fn stop_token_ids(&self, config: &GenerationConfig) -> Vec<usize> {
        config
            .stop_tokens
            .iter()
            .filter_map(|token| self.vocab.encode(token))
            .collect()
    }

    fn sample_next(
        &self,
        logits: &Array1<f32>,
        generated: &[usize],
        config: &GenerationConfig,
        rng: &mut StdRng,
    ) -> usize {
        let temperature = config.temperature.max(0.01);
        let mut logits = logits.mapv(|value| value / temperature);

        if config.repetition_penalty > 1.0 {
            for &token in generated {
                if let Some(value) = logits.get_mut(token) {
                    if *value > 0.0 {
                        *value /= config.repetition_penalty;
                    } else {
                        *value *= config.repetition_penalty;
                    }
                }
            }
        }

        let mut probabilities = Vec::<(usize, f32)>::with_capacity(logits.len());
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exponents = logits.mapv(|value| (value - max_logit).exp());
        let denominator = exponents.sum();
        for (index, probability) in exponents.iter().enumerate() {
            probabilities.push((index, *probability / denominator));
        }

        probabilities.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        if config.top_k > 0 && config.top_k < probabilities.len() {
            probabilities.truncate(config.top_k);
        }

        if config.top_p > 0.0 && config.top_p < 1.0 {
            let mut cumulative = 0.0;
            let mut cutoff = probabilities.len();
            for (index, (_, probability)) in probabilities.iter().enumerate() {
                cumulative += probability;
                if cumulative >= config.top_p {
                    cutoff = index + 1;
                    break;
                }
            }
            probabilities.truncate(cutoff);
        }

        let probability_sum: f32 = probabilities.iter().map(|(_, value)| value).sum();
        if config.temperature <= 0.01 || (config.top_k == 1 && probabilities.len() == 1) {
            return probabilities[0].0;
        }

        let mut threshold = rng.random::<f32>() * probability_sum.max(f32::EPSILON);
        for (token, probability) in probabilities {
            threshold -= probability;
            if threshold <= 0.0 {
                return token;
            }
        }

        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(index, _)| index)
            .unwrap_or(0)
    }

    fn beam_search(&mut self, text: &str, config: &GenerationConfig) -> Vec<usize> {
        let mut prompt = self.tokenize(text);
        if prompt.is_empty() {
            return Vec::new();
        }
        if prompt.len() >= MAX_SEQ_LEN {
            prompt = prompt.split_off(prompt.len() - (MAX_SEQ_LEN - 1));
        }

        let prompt_len = prompt.len();
        let max_new = config
            .max_new_tokens
            .min(MAX_SEQ_LEN.saturating_sub(prompt_len));
        let stop_ids = self.stop_token_ids(config);
        let mut beams: Vec<(Vec<usize>, f32, bool)> = vec![(prompt, 0.0, false)];
        let mut rng = StdRng::seed_from_u64(config.seed);

        for _ in 0..max_new {
            let mut candidates: Vec<(Vec<usize>, f32, bool)> = Vec::new();

            for (sequence, score, finished) in beams {
                if finished {
                    candidates.push((sequence, score, true));
                    continue;
                }

                let mut input = Array2::zeros((1, sequence.len()));
                input.row_mut(0).assign(
                    &sequence
                        .iter()
                        .map(|&token| token as f32)
                        .collect::<Array1<f32>>(),
                );
                for layer in &mut self.network {
                    input = layer.forward(&input);
                }

                if input.nrows() == 0 || input.ncols() == 0 {
                    continue;
                }

                let logits = input.row(input.nrows() - 1).to_owned();
                let temperature = config.temperature.max(0.01);
                let mut logits = logits.mapv(|value| value / temperature);

                for &token in &sequence {
                    if config.repetition_penalty > 1.0
                        && let Some(value) = logits.get_mut(token)
                    {
                        if *value > 0.0 {
                            *value /= config.repetition_penalty;
                        } else {
                            *value *= config.repetition_penalty;
                        }
                    }
                }

                let mut probabilities = Vec::<(usize, f32)>::with_capacity(logits.len());
                let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exponents = logits.mapv(|value| (value - max_logit).exp());
                let denominator = exponents.sum();
                for (index, probability) in exponents.iter().enumerate() {
                    probabilities.push((index, *probability / denominator));
                }

                probabilities
                    .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

                if config.top_k > 0 && config.top_k < probabilities.len() {
                    probabilities.truncate(config.top_k);
                }

                if config.top_p > 0.0 && config.top_p < 1.0 {
                    let mut cumulative = 0.0;
                    let mut cutoff = probabilities.len();
                    for (index, (_, probability)) in probabilities.iter().enumerate() {
                        cumulative += probability;
                        if cumulative >= config.top_p {
                            cutoff = index + 1;
                            break;
                        }
                    }
                    probabilities.truncate(cutoff);
                }

                let probability_sum: f32 = probabilities.iter().map(|(_, value)| value).sum();
                let mut threshold = rng.random::<f32>() * probability_sum.max(f32::EPSILON);
                let mut next_token = 0;
                for (token, probability) in probabilities {
                    threshold -= probability;
                    if threshold <= 0.0 {
                        next_token = token;
                        break;
                    }
                }

                let mut new_sequence = sequence.clone();
                new_sequence.push(next_token);

                let mut new_score = score;
                if let Some(logit) = logits.get(next_token) {
                    new_score -= logit.log2();
                }

                candidates.push((new_sequence, new_score, stop_ids.contains(&next_token)));
            }

            beams = candidates
                .into_iter()
                .fold(Vec::new(), |mut acc, candidate| {
                    if acc.len() < config.beam_width {
                        acc.push(candidate);
                    } else {
                        let min_score = acc
                            .iter()
                            .map(|(_, score, _)| *score)
                            .fold(f32::INFINITY, f32::min);
                        let candidate_score = candidate.1;
                        if candidate_score < min_score {
                            if let Some(pos) =
                                acc.iter().position(|(_, score, _)| *score == min_score)
                            {
                                acc[pos] = candidate;
                            }
                        }
                    }
                    acc
                });
        }

        let best_beam = beams
            .into_iter()
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(sequence, _, _)| {
                if sequence.len() > prompt_len {
                    sequence[prompt_len..].to_vec()
                } else {
                    Vec::new()
                }
            });

        best_beam.unwrap_or_default()
    }

    pub fn export_checkpoint(&self) -> Result<ModelCheckpoint, String> {
        let mut embeddings = None;
        let mut transformers = Vec::new();
        let mut output_projection = None;

        for layer in &self.network {
            match layer.export_checkpoint()? {
                LayerCheckpoint::Embeddings(checkpoint) => embeddings = Some(checkpoint),
                LayerCheckpoint::Transformer(checkpoint) => transformers.push(checkpoint),
                LayerCheckpoint::OutputProjection(checkpoint) => {
                    output_projection = Some(checkpoint)
                }
            }
        }

        Ok(ModelCheckpoint {
            format_version: 1,
            vocab_words: self.vocab.words.clone(),
            embedding_dim: EMBEDDING_DIM,
            hidden_dim: HIDDEN_DIM,
            max_seq_len: MAX_SEQ_LEN,
            num_heads: transformers
                .first()
                .map(|transformer| transformer.attention.num_heads)
                .unwrap_or(4),
            embeddings: embeddings.ok_or("Checkpoint has no embeddings layer")?,
            transformers,
            output_projection: output_projection
                .ok_or("Checkpoint has no output projection layer")?,
        })
    }

    pub fn save_checkpoint(&self, path: &std::path::Path) -> Result<(), String> {
        let checkpoint = self.export_checkpoint()?;

        let is_json_file = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));

        if is_json_file {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|error| format!("Failed to create model directory: {error}"))?;
            }
            let json = serde_json::to_vec_pretty(&checkpoint)
                .map_err(|error| format!("Failed to serialize model: {error}"))?;
            return std::fs::write(path, json)
                .map_err(|error| format!("Failed to save model: {error}"));
        }

        std::fs::create_dir_all(path)
            .map_err(|error| format!("Failed to create model directory: {error}"))?;

        let manifest = ModelManifest {
            format_version: 2,
            vocab_size: checkpoint.vocab_words.len(),
            embedding_dim: checkpoint.embedding_dim,
            hidden_dim: checkpoint.hidden_dim,
            max_seq_len: checkpoint.max_seq_len,
            num_heads: checkpoint.num_heads,
            transformer_count: checkpoint.transformers.len(),
        };
        let vocabulary = VocabularyCheckpoint {
            words: checkpoint.vocab_words.clone(),
        };
        let transformers = TransformersCheckpoint {
            transformers: checkpoint.transformers.clone(),
        };

        let manifest_json = serde_json::to_vec_pretty(&manifest)
            .map_err(|error| format!("Failed to serialize manifest.json: {error}"))?;
        let vocabulary_json = serde_json::to_vec_pretty(&vocabulary)
            .map_err(|error| format!("Failed to serialize vocabulary.json: {error}"))?;
        let embeddings_json = serde_json::to_vec_pretty(&checkpoint.embeddings)
            .map_err(|error| format!("Failed to serialize embeddings.json: {error}"))?;
        let transformers_json = serde_json::to_vec_pretty(&transformers)
            .map_err(|error| format!("Failed to serialize transformers.json: {error}"))?;
        let output_json = serde_json::to_vec_pretty(&checkpoint.output_projection)
            .map_err(|error| format!("Failed to serialize output_projection.json: {error}"))?;

        std::fs::write(path.join("manifest.json"), manifest_json)
            .map_err(|error| format!("Failed to save manifest.json: {error}"))?;
        std::fs::write(path.join("vocabulary.json"), vocabulary_json)
            .map_err(|error| format!("Failed to save vocabulary.json: {error}"))?;
        std::fs::write(path.join("embeddings.json"), embeddings_json)
            .map_err(|error| format!("Failed to save embeddings.json: {error}"))?;
        std::fs::write(path.join("transformers.json"), transformers_json)
            .map_err(|error| format!("Failed to save transformers.json: {error}"))?;
        std::fs::write(path.join("output_projection.json"), output_json)
            .map_err(|error| format!("Failed to save output_projection.json: {error}"))
    }

    pub fn load_checkpoint(path: &std::path::Path) -> Result<Self, String> {
        let checkpoint = if path.is_dir() || path.join("manifest.json").is_file() {
            let read_json = |name: &str| -> Result<Vec<u8>, String> {
                std::fs::read(path.join(name))
                    .map_err(|error| format!("Failed to read {name}: {error}"))
            };

            let manifest: ModelManifest = serde_json::from_slice(&read_json("manifest.json")?)
                .map_err(|error| format!("Failed to parse manifest.json: {error}"))?;
            if manifest.format_version != 2 {
                return Err(format!(
                    "Unsupported split checkpoint format {}",
                    manifest.format_version
                ));
            }

            let vocabulary: VocabularyCheckpoint =
                serde_json::from_slice(&read_json("vocabulary.json")?)
                    .map_err(|error| format!("Failed to parse vocabulary.json: {error}"))?;
            let embeddings: EmbeddingCheckpoint =
                serde_json::from_slice(&read_json("embeddings.json")?)
                    .map_err(|error| format!("Failed to parse embeddings.json: {error}"))?;
            let transformers: TransformersCheckpoint =
                serde_json::from_slice(&read_json("transformers.json")?)
                    .map_err(|error| format!("Failed to parse transformers.json: {error}"))?;
            let output_projection: OutputProjectionCheckpoint =
                serde_json::from_slice(&read_json("output_projection.json")?)
                    .map_err(|error| format!("Failed to parse output_projection.json: {error}"))?;

            ModelCheckpoint {
                format_version: 1,
                vocab_words: vocabulary.words,
                embedding_dim: manifest.embedding_dim,
                hidden_dim: manifest.hidden_dim,
                max_seq_len: manifest.max_seq_len,
                num_heads: manifest.num_heads,
                embeddings,
                transformers: transformers.transformers,
                output_projection,
            }
        } else {
            let json = std::fs::read(path)
                .map_err(|error| format!("Failed to read model checkpoint: {error}"))?;
            let checkpoint: ModelCheckpoint = serde_json::from_slice(&json)
                .map_err(|error| format!("Failed to parse model checkpoint: {error}"))?;

            if checkpoint.format_version != 1 {
                return Err(format!(
                    "Unsupported checkpoint format {}",
                    checkpoint.format_version
                ));
            }
            checkpoint
        };

        let vocab_words_refs: Vec<&str> = checkpoint
            .vocab_words
            .iter()
            .map(|word| word.as_str())
            .collect();
        let vocab = Vocab::new(vocab_words_refs);

        let mut embeddings = Embeddings::new(vocab.clone());
        embeddings.restore_checkpoint(&checkpoint.embeddings)?;

        let mut network: Vec<Box<dyn Layer>> = vec![Box::new(embeddings)];
        for transformer_checkpoint in &checkpoint.transformers {
            let mut transformer = TransformerBlock::new_with_heads(
                checkpoint.embedding_dim,
                checkpoint.hidden_dim,
                checkpoint.num_heads,
            );
            transformer.restore_checkpoint(transformer_checkpoint)?;
            network.push(Box::new(transformer));
        }

        let mut output_projection =
            OutputProjection::new(checkpoint.embedding_dim, checkpoint.vocab_words.len());
        output_projection.restore_checkpoint(&checkpoint.output_projection)?;
        network.push(Box::new(output_projection));

        Ok(Self { vocab, network })
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LearningRateSchedule {
    Constant,
    StepDecay { step_size: usize, gamma: f32 },
    CosineDecay,
}

#[derive(Debug, Clone)]
pub struct TrainingConfig {
    pub epochs: usize,
    pub learning_rate: f32,
    pub batch_size: usize,
    pub validation_fraction: f32,
    pub patience: usize,
    pub lr_schedule: LearningRateSchedule,
    pub seed: u64,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            epochs: 100,
            learning_rate: 0.0005,
            batch_size: 8,
            validation_fraction: 0.1,
            patience: 10,
            lr_schedule: LearningRateSchedule::CosineDecay,
            seed: 42,
            weight_decay: 0.0001,
            max_grad_norm: 5.0,
        }
    }
}

impl TrainingConfig {
    pub fn new(epochs: usize, learning_rate: f32) -> Self {
        Self {
            epochs,
            learning_rate,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrainingMetrics {
    pub epoch: usize,
    pub learning_rate: f32,
    pub train_loss: f32,
    pub train_accuracy: f32,
    pub train_perplexity: f32,
    pub validation_loss: f32,
    pub validation_accuracy: f32,
    pub validation_perplexity: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GenerationConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub beam_width: usize,
    pub max_new_tokens: usize,
    pub seed: u64,
    pub stop_tokens: Vec<String>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
            beam_width: 1,
            max_new_tokens: MAX_SEQ_LEN,
            seed: 42,
            stop_tokens: vec!["</s>".to_string()],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightMatrix {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<f32>,
}

impl WeightMatrix {
    pub fn from_ndarray(matrix: &Array2<f32>) -> Self {
        Self {
            rows: matrix.nrows(),
            cols: matrix.ncols(),
            values: matrix.iter().copied().collect(),
        }
    }

    pub fn to_ndarray(&self) -> Result<Array2<f32>, String> {
        Array2::from_shape_vec((self.rows, self.cols), self.values.clone())
            .map_err(|error| format!("Invalid checkpoint weight shape: {error}"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingCheckpoint {
    pub token_embeddings: WeightMatrix,
    pub positional_embeddings: WeightMatrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionCheckpoint {
    pub num_heads: usize,
    pub w_q: WeightMatrix,
    pub w_k: WeightMatrix,
    pub w_v: WeightMatrix,
    pub w_o: WeightMatrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedForwardCheckpoint {
    pub w1: WeightMatrix,
    pub b1: WeightMatrix,
    pub w2: WeightMatrix,
    pub b2: WeightMatrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerNormCheckpoint {
    pub gamma: WeightMatrix,
    pub beta: WeightMatrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformerCheckpoint {
    pub attention: AttentionCheckpoint,
    pub feed_forward: FeedForwardCheckpoint,
    pub norm1: LayerNormCheckpoint,
    pub norm2: LayerNormCheckpoint,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutputProjectionCheckpoint {
    pub w_out: WeightMatrix,
    pub b_out: WeightMatrix,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(clippy::large_enum_variant)]
pub enum LayerCheckpoint {
    Embeddings(EmbeddingCheckpoint),
    Transformer(TransformerCheckpoint),
    OutputProjection(OutputProjectionCheckpoint),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub format_version: u32,
    pub vocab_size: usize,
    pub embedding_dim: usize,
    pub hidden_dim: usize,
    pub max_seq_len: usize,
    pub num_heads: usize,
    pub transformer_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocabularyCheckpoint {
    pub words: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformersCheckpoint {
    pub transformers: Vec<TransformerCheckpoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCheckpoint {
    pub format_version: u32,
    pub vocab_words: Vec<String>,
    pub embedding_dim: usize,
    pub hidden_dim: usize,
    pub max_seq_len: usize,
    pub num_heads: usize,
    pub embeddings: EmbeddingCheckpoint,
    pub transformers: Vec<TransformerCheckpoint>,
    pub output_projection: OutputProjectionCheckpoint,
}
