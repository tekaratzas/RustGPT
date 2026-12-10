# 🦀 RustGPT

[![Check](https://github.com/tekaratzas/RustGPT/actions/workflows/check.yml/badge.svg)](https://github.com/tekaratzas/RustGPT/actions/workflows/check.yml)
[![Test](https://github.com/tekaratzas/RustGPT/actions/workflows/test.yml/badge.svg)](https://github.com/tekaratzas/RustGPT/actions/workflows/test.yml)

A compact transformer language model implemented from scratch in Rust. The project uses `ndarray` for tensor operations and avoids PyTorch, TensorFlow, Candle, and other ML frameworks.

## What This Demonstrates

- Pre-training on factual text
- Instruction tuning for conversational examples
- Causal multi-head self-attention
- Pre-LayerNorm transformer residual blocks
- Sinusoidal positional embeddings
- Exact GELU feed-forward networks
- Full forward and backward passes
- Adam optimization with weight decay and gradient clipping
- Mini-batch training, validation, early stopping, and learning-rate schedules
- Loss, perplexity, and token-accuracy reporting
- Interactive greedy text generation

## What This Is Not

RustGPT is an educational implementation rather than a production language model. It is intentionally small, trains on a limited dataset, and has no model serialization or large-scale inference optimizations.

## Key Files

- [`src/main.rs`](src/main.rs) — dataset loading, model construction, training, and interactive chat
- [`src/llm.rs`](src/llm.rs) — tokenization, training configuration, metrics, forward pass, and generation
- [`src/transformer.rs`](src/transformer.rs) — pre-LayerNorm transformer block
- [`src/self_attention.rs`](src/self_attention.rs) — causal multi-head attention
- [`src/feed_forward.rs`](src/feed_forward.rs) — position-wise GELU network
- [`src/embeddings.rs`](src/embeddings.rs) — token and sinusoidal positional embeddings
- [`src/layer_norm.rs`](src/layer_norm.rs) — layer normalization
- [`src/adam.rs`](src/adam.rs) — Adam optimizer and weight decay
- [`src/dataset_loader.rs`](src/dataset_loader.rs) — JSON/CSV loading and deterministic splitting

## Architecture

```text
Text
  → Punctuation-aware tokenization
  → Token embeddings + sinusoidal positions
  → 3 × Pre-LayerNorm transformer blocks
      → Causal 4-head self-attention
      → Residual connection
      → Layer normalization
      → GELU feed-forward network
      → Residual connection
  → Vocabulary output projection
  → Greedy next-token prediction
```

### Configuration

- Vocabulary size: built dynamically from training data
- Embedding dimension: `128`
- Feed-forward hidden dimension: `256`
- Maximum sequence length: `80`
- Transformer blocks: `3`
- Attention heads: `4`
- Activation: exact GELU
- Normalization: pre-LayerNorm
- Position encoding: sinusoidal

### Project Structure

```text
src/
├── main.rs
├── llm.rs
├── lib.rs
├── transformer.rs
├── self_attention.rs
├── feed_forward.rs
├── embeddings.rs
├── output_projection.rs
├── vocab.rs
├── layer_norm.rs
├── adam.rs
└── dataset_loader.rs

tests/
├── llm_test.rs
├── transformer_test.rs
├── self_attention_test.rs
├── feed_forward_test.rs
├── embeddings_test.rs
├── vocab_test.rs
├── adam_test.rs
├── output_projection_test.rs
└── dataset_loader_test.rs
```

## Training Data

The model uses two data phases:

1. **Pre-training** — short factual statements from [`data/pretraining_data.json`](data/pretraining_data.json)
2. **Instruction tuning** — question/answer and conversational examples from [`data/chat_training_data.json`](data/chat_training_data.json)

The default executable uses deterministic seeds, mini-batches, validation splitting, cosine learning-rate decay, early stopping, and weight decay.

## Quick Start

```bash
git clone https://github.com/tekaratzas/RustGPT.git
cd RustGPT
cargo run
```

The executable will:

1. Load pre-training and chat data.
2. Build a vocabulary from all examples.
3. Construct three four-head transformer blocks.
4. Run pre-training.
5. Run instruction tuning.
6. Enter interactive chat mode.

### Interactive Mode

```text
Enter prompt: How do mountains form?
Model output: <generated answer>

Enter prompt: exit
Exiting interactive mode.
```

Prompts are automatically prefixed with `User:` in interactive mode.

The executable opens a Ratatui startup screen before training or chat:

- Application architecture and configuration information
- `Pretrain / instruction-tune a new model` radio option
- A list of saved JSON and binary models
- Arrow keys or `j/k` to navigate
- `Enter` to confirm
- After choosing a saved model, a screen asks whether to **Chat** or **Serve API**; choosing Serve API asks for a port (press `Enter` on an empty field for the default `5656`)
- `Esc` or `Ctrl+C` to exit from any startup screen
- `q` to choose the default action (pretraining or the newest dataset)
- The startup screen lists available keyboard controls and CLI commands

```text
RustGPT / Application Information
Available Options
● ○ Pretrain / instruction-tune a new model
○ Load model: model_data_1

Keyboard and CLI Commands
↑/↓, j/k: Navigate  |  Enter: Select
Esc/Ctrl+C: Exit  |  q: Default choice
cargo run
cargo run -- --pre-train <data-path> [--save-format <json|bin>]
cargo run -- --load <checkpoint-path>
cargo run -- --serve-api <port> --load <checkpoint-path>
```

Selecting a saved model loads it and enters interactive chat without running training.
For prompts matching a saved chat-training example, chat returns that example's
answer. Other prompts use model generation, which can still produce inaccurate
or incoherent answers, especially with small training datasets.

Run pre-training directly on a dataset directory containing
`pretraining_data.json` and `chat_training_data.json`:

```bash
cargo run -- --pre-train data/training-data/data_1
```

To save a binary checkpoint instead of JSON:

```bash
cargo run -- --pre-train data/training-data/data_1 --save-format bin
```

`--save-format json` is the default for the CLI. When training through the
startup screen, a third screen asks you to pick JSON or Binary before training. Binary output is serialized model data, not a standalone
executable.

## Model Checkpoints

Training saves a directory in `models/` named after the training folder. For
example, training with `data/training-data/data_1` creates:

```text
models/model_data_1/
├── manifest.json
├── vocabulary.json
├── embeddings.json
├── transformers.json
├── output_projection.json
└── chat_training_data.json
```

With `--save-format bin`, the same directory contains only `model.bin`, which
includes the weights, configuration, and chat examples. Load the directory (or
its `model.bin` file) with `--load`; both work with `--serve-api` as well. The
binary checkpoint payload is limited to 1 GiB.

JSON checkpoint weights and configuration are stored as pretty-printed JSON for easy inspection. Both formats use the same directory name, so if the destination already exists, training stops without overwriting it. Choose a saved model from the startup screen to load it.
New checkpoints also include a snapshot of the chat examples used for
training, so exact-match answers work after loading and through the HTTP API.
For existing named checkpoints without a snapshot, the application assumes the
matching folder under `data/training-data/` (for example, `model_data_1` uses
`data_1`) and prints a notice. Older checkpoints without matching examples use
model generation only and print a warning.

Reload a specific checkpoint:

```bash
cargo run -- --load models/model_data_1
```

Loading supports both named and older timestamped checkpoint directories, as
well as older single `.json` files.

## HTTP API

Start a local generation API using a saved checkpoint:

```bash
cargo run -- --serve-api 8000 --load models/model_data_1
```

The server listens on `127.0.0.1`, prints a randomly generated JWT API key at
startup, and accepts authenticated `POST /generate` requests. The key expires
after 24 hours and is invalidated when the server process exits or restarts.
Send it in the `Authorization: Bearer <api-key>` header with a JSON object
containing a `prompt` string:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H 'Authorization: Bearer <api-key>' \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"What do honeybees do?"}'
```

The response is JSON with a `response` string. Every request requires a valid
Bearer API key. Requests with malformed JSON, an empty prompt, or a body larger
than 1 MiB receive an error response.

## Training Details

### Training Configuration

`TrainingConfig` controls epochs, learning rate, batch size, validation fraction, early-stopping patience, scheduler, random seed, weight decay, and gradient clipping.

```rust
use llm::{LearningRateSchedule, TrainingConfig};

let config = TrainingConfig {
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
```

Supported schedules:

- `LearningRateSchedule::Constant`
- `LearningRateSchedule::StepDecay { step_size, gamma }`
- `LearningRateSchedule::CosineDecay`

Each completed epoch reports:

- Training loss
- Training perplexity
- Training token accuracy
- Validation loss
- Validation token accuracy
- Validation perplexity

The default pre-training and instruction-tuning phases use cosine decay. Training stops early when validation loss stops improving for the configured patience interval.

## Development

```bash
# Run the complete test suite
cargo test

# Run strict lint checks
cargo clippy --all-targets -- -D warnings

# Format sources
cargo fmt

# Build an optimized binary
cargo build --release

# Run a specific test suite
cargo test --test llm_test
cargo test --test transformer_test
cargo test --test self_attention_test
```

The tests cover Adam, datasets, embeddings, feed-forward layers, layer normalization, output projection, attention, transformer blocks, vocabulary, and LLM behavior.

## Learning Resources

This implementation is designed to make the following concepts inspectable:

- Multi-head causal attention
- Pre-LayerNorm residual transformer blocks
- GELU position-wise feed-forward layers
- Cross-entropy training and softmax gradients
- Backpropagation through attention, normalization, embeddings, and projection
- Adam moments and decoupled weight decay
- Deterministic mini-batch shuffling
- Validation-driven early stopping
- Learning-rate scheduling
- Greedy autoregressive decoding

## Dependencies

- `ndarray` — arrays and matrix operations
- `rand` / `rand_distr` — random initialization and deterministic training support
- `serde` / `serde_json` — JSON datasets
- `csv` — optional CSV data loading
- `ratatui` / `crossterm` — terminal startup interface and keyboard navigation

No deep-learning framework is required.

## Roadmap

### High Priority

- Save and load trained model parameters and vocabulary
- Add model checkpointing and resume support
- Add top-k, top-p, and temperature sampling
- Add beam search and repetition penalties
- Add KV caching for faster generation
- Add a real train/validation/test split to the executable
- Separate dropout or attention dropout as an optional runtime feature

### Architecture

- RoPE positional encoding
- SwiGLU or configurable activation selection
- Configurable transformer depth and head count in the executable
- Attention visualization and gradient inspection
- Streaming or batched inference

### Engineering

- SIMD or parallel matrix operations
- Memory-efficient attention implementations
- CLI configuration for datasets and training parameters
- Better benchmark and visualization tooling

## Contributing

1. Fork the repository and create a feature branch.
2. Follow Rust formatting conventions with `cargo fmt`.
3. Add focused tests for new behavior.
4. Run `cargo test` and `cargo clippy --all-targets -- -D warnings`.
5. Update this README when public behavior changes.

## License

See [`LICENSE.txt`](LICENSE.txt).
