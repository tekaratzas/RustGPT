use ndarray::{Array1, Array2, s};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

use super::*;
use crate::MAX_SEQ_LEN;

impl LLM {
    #[allow(dead_code)]
    /// Trains on text examples for fixed epochs at one learning rate.
    /// This simple interface builds a default `TrainingConfig` and discards metrics.
    pub fn train(&mut self, data: Vec<&str>, epochs: usize, lr: f32) {
        let config = TrainingConfig::new(epochs, lr);
        let _ = self.train_with_config(data, &config);
    }

    /// Trains the model and returns metrics for each completed epoch.
    ///
    /// Texts are shuffled into training and validation splits. For each training
    /// example, the model predicts target tokens, measures cross-entropy loss,
    /// backpropagates gradients, clips unusually large gradients, and updates
    /// weights using the configured learning-rate schedule and weight decay.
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

        // Held-out examples measure generalization rather than memorization.
        let (validation_indices, training_indices) = indices.split_at(validation_size);
        let mut training_indices = training_indices.to_vec();
        let validation_indices = validation_indices.to_vec();

        let mut history = Vec::new();
        let mut best_validation_loss = f32::INFINITY;
        let mut epochs_without_improvement = 0;

        for epoch in 0..config.epochs {
            training_indices.shuffle(&mut rng);
            // A schedule changes update size across epochs, not the model architecture.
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
                    // Token IDs are floats because the layer interface accepts numeric arrays.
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
                    // Limit the combined gradient magnitude before the parameter updates.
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

    /// Tokenizes one example and identifies which positions should teach the model.
    /// Returns token IDs, the first output row to score, and expected target IDs;
    /// examples too short to form an input/target pair return `None`.
    pub(super) fn prepare_training_parts(
        &self,
        text: &str,
    ) -> Option<(Vec<usize>, usize, Vec<usize>)> {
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
                // For chat examples, score only the assistant response, not the prompt.
                let target_ids = row[prefix_len..].to_vec();
                if !target_ids.is_empty() {
                    return Some((row, prefix_len.saturating_sub(1), target_ids));
                }
            }
        }

        let target_ids = row[1..].to_vec();
        (!target_ids.is_empty()).then_some((row, 0, target_ids))
    }

    /// Takes the dataset and selected example indices; returns `(loss, accuracy)`.
    /// This pass updates no weights, so it estimates performance on held-out data.
    pub(super) fn evaluate_indices(&mut self, data: &[&str], indices: &[usize]) -> (f32, f32) {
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

    /// Computes average cross-entropy loss for predicted probabilities and target IDs.
    /// Loss is low when the correct token receives high probability; its exponential,
    /// perplexity, describes the model's effective choice uncertainty.
    pub(super) fn cross_entropy_loss_step(probs: &Array2<f32>, target: &[usize]) -> f32 {
        if probs.shape()[0] != target.len() || probs.shape()[1] == 0 {
            return 0.0;
        }
        let mut loss = 0.0;
        let mut valid_targets = 0;
        for (row_idx, &target_idx) in target.iter().enumerate() {
            if target_idx >= probs.shape()[1] {
                continue;
            }
            // Negative log probability strongly penalizes an unlikely correct token.
            loss -= probs[[row_idx, target_idx]].max(1e-15).ln();
            valid_targets += 1;
        }
        if valid_targets == 0 {
            0.0
        } else {
            loss / valid_targets as f32
        }
    }

    /// Takes predicted probabilities and target token IDs; returns gradients or `None`
    /// if their dimensions do not match. These gradients are backpropagated through
    /// the network to update its weights.
    pub(super) fn compute_gradients_step(
        probs: &Array2<f32>,
        target: &[usize],
    ) -> Option<Array2<f32>> {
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

    /// Takes mutable gradients and a maximum norm, scaling them in place when needed.
    /// Clipping preserves gradient direction while reducing unstable oversized updates.
    pub(super) fn clip_gradients(grads: &mut Array2<f32>, max_norm: f32) {
        let norm = grads.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if max_norm > 0.0 && norm > max_norm {
            let scale = max_norm / norm;
            grads.mapv_inplace(|x| x * scale);
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
/// Strategies for changing the learning rate over training epochs.
pub enum LearningRateSchedule {
    /// Keeps every parameter update at the configured base rate.
    Constant,
    /// Multiplies the rate by `gamma` after each `step_size` epochs.
    StepDecay { step_size: usize, gamma: f32 },
    /// Smoothly lowers the rate toward zero following half of a cosine curve.
    CosineDecay,
}

#[derive(Debug, Clone)]
/// Settings that control how examples are split and how model weights are learned.
pub struct TrainingConfig {
    /// Number of full passes (epochs) over the training portion of the data.
    pub epochs: usize,
    /// Base step size for gradient-based parameter updates.
    pub learning_rate: f32,
    /// Maximum number of examples grouped into one batch.
    pub batch_size: usize,
    /// Fraction of examples held out for validation rather than weight updates.
    pub validation_fraction: f32,
    /// Stops after this many epochs without improved validation loss; zero disables it.
    pub patience: usize,
    /// Rule used to adjust the learning rate during training.
    pub lr_schedule: LearningRateSchedule,
    /// Seed for reproducible shuffling of examples.
    pub seed: u64,
    /// Regularization strength that discourages weights from growing too large.
    pub weight_decay: f32,
    /// Maximum combined gradient norm; a non-positive value disables clipping.
    pub max_grad_norm: f32,
}

impl Default for TrainingConfig {
    /// Supplies a reproducible training setup with validation and scheduled decay.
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
    /// Creates a configuration with the requested epochs and base learning rate.
    /// All other settings come from `Default`.
    pub fn new(epochs: usize, learning_rate: f32) -> Self {
        Self {
            epochs,
            learning_rate,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Summary of training and held-out validation performance for one epoch.
pub struct TrainingMetrics {
    /// Zero-based index of the completed epoch.
    pub epoch: usize,
    /// Learning rate actually used for parameter updates during this epoch.
    pub learning_rate: f32,
    /// Mean cross-entropy loss on training examples; lower is better.
    pub train_loss: f32,
    /// Fraction of training target tokens predicted correctly by greedy decoding.
    pub train_accuracy: f32,
    /// Exponential of training loss, expressing effective token-choice uncertainty.
    pub train_perplexity: f32,
    /// Mean cross-entropy loss on held-out validation examples.
    pub validation_loss: f32,
    /// Fraction of validation target tokens predicted correctly.
    pub validation_accuracy: f32,
    /// Exponential of validation loss; useful for comparing language-model quality.
    pub validation_perplexity: f32,
}
