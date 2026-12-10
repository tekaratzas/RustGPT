use ndarray::{Array1, Array2};
use rand::{Rng, SeedableRng, rngs::StdRng};

use super::*;
use crate::MAX_SEQ_LEN;

impl LLM {
    /// Generates a continuation using the default sampling and stopping settings.
    /// Takes a text prompt and returns generated vocabulary words joined by spaces.
    pub fn predict(&mut self, text: &str) -> String {
        self.predict_with_config(text, &GenerationConfig::default())
    }

    /// Generates text using the supplied decoding strategy and settings.
    /// The model repeatedly computes next-token logits, chooses token IDs, then
    /// decodes them to words. A beam width above one selects beam search.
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
    /// Generates one continuation per prompt, varying the random seed by index.
    /// Distinct deterministic seeds keep each prompt's random stream independent.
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

    /// Runs autoregressive decoding and returns only newly generated token IDs.
    /// Each step uses the final position's logits to predict and append one token;
    /// generation ends at a stop token or sequence limit.
    pub(super) fn forward(&mut self, text: &str, config: &GenerationConfig) -> Vec<usize> {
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

    /// Converts each row of raw logits into probabilities that sum to one.
    /// Subtracting the row maximum before exponentiation keeps softmax numerically
    /// stable without changing the resulting probabilities.
    pub(super) fn softmax(logits: &Array2<f32>) -> Array2<f32> {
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

    /// Chooses the highest-probability token from each probability row.
    /// Greedy decoding is deterministic, but a locally best token may lead to a
    /// less suitable continuation later.
    pub(super) fn greedy_decode(probs: &Array2<f32>) -> Vec<usize> {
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

    /// Resolves configured stop-token strings into IDs in this vocabulary.
    pub(super) fn stop_token_ids(&self, config: &GenerationConfig) -> Vec<usize> {
        config
            .stop_tokens
            .iter()
            .filter_map(|token| self.vocab.encode(token))
            .collect()
    }

    /// Selects one token from logits, generated IDs, decoding settings, and a seeded RNG.
    /// Returns the chosen vocabulary ID. Temperature flattens or sharpens
    /// probabilities; top-k limits choices to likely tokens, while top-p retains
    /// the smallest likely prefix reaching its probability threshold. Low
    /// temperature instead chooses greedily.
    pub(super) fn sample_next(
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
        // Shift before exponentiation so large logits do not overflow.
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

    /// Takes a text prompt and generation settings, then returns new token IDs.
    /// Beam search keeps up to `beam_width` partial sequences and expands them over
    /// successive steps. It explores alternatives greedy decoding discards, at
    /// a higher compute cost.
    pub(super) fn beam_search(&mut self, text: &str, config: &GenerationConfig) -> Vec<usize> {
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
                // Stable softmax: subtracting the maximum preserves relative probabilities.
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

            // Keep the lowest accumulated negative-log score, meaning the likeliest beams.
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
                        if candidate_score < min_score
                            && let Some(pos) =
                                acc.iter().position(|(_, score, _)| *score == min_score)
                        {
                            acc[pos] = candidate;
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
}

#[derive(Debug, Clone, PartialEq)]
/// Controls how prompts are extended into generated text.
pub struct GenerationConfig {
    /// Scales logits before softmax; lower values favor high-scoring tokens.
    pub temperature: f32,
    /// Restricts sampling to this many highest-probability tokens; zero disables top-k.
    pub top_k: usize,
    /// Keeps the smallest high-probability prefix reaching this mass; one disables top-p.
    pub top_p: f32,
    /// Discourages tokens already generated when greater than one.
    pub repetition_penalty: f32,
    /// Number of candidate continuations for beam search; one uses ordinary decoding.
    pub beam_width: usize,
    /// Maximum number of additional tokens to produce.
    pub max_new_tokens: usize,
    /// Seed for repeatable stochastic token selection.
    pub seed: u64,
    /// Token strings that stop generation when selected.
    pub stop_tokens: Vec<String>,
}

impl Default for GenerationConfig {
    /// Provides deterministic greedy defaults with an end-of-sequence stop token.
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
