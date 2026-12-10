# Tiny GPT

A GPT-style decoder-only Transformer implemented in PyTorch for learning how language models work.

Tiny GPT trains on **Tiny Shakespeare**, learning to predict the next character in a sequence. It then generates text one character at a time from a starting prompt. The code prioritizes readability and understanding over performance optimization.

## What's implemented

- Character-level tokenization with a vocabulary built from the dataset.
- Learned token and positional embeddings.
- Causal multi-head self-attention, so each character attends only to itself and earlier characters.
- Transformer blocks with feed-forward networks, GELU activation, layer normalization, residual connections, and dropout.
- Next-character prediction with cross-entropy loss, AdamW optimization, and gradient clipping.
- Training and validation loss tracking, checkpoint saving, and text generation with temperature sampling.

## How to run

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/) first. The project selects **Python 3.12** through `.python-version`.

### 1. Clone and set up

```sh
git clone https://github.com/suraj-yadav-aiml/tiny-gpt.git
cd tiny-gpt
uv sync
```

`uv sync` creates a `.venv` virtual environment and installs the dependencies defined in `pyproject.toml` using `uv.lock`. The commands below use that environment automatically; manual activation is unnecessary.

PyTorch is configured to use the CUDA 12.6 package index. The code selects CUDA when available and otherwise uses CPU. Training on CPU takes longer.

### 2. Train the model

```sh
uv run python train.py
```

The training script:

1. Loads `data/tiny_shakespeare.txt`, downloading it if the file is missing.
2. Builds the character vocabulary and splits the text into 90% training and 10% validation data.
3. Trains the model and reports training and validation losses.
4. Saves the model weights, configuration, vocabulary, loss history, and training time to `checkpoints/tiny_gpt.pt`.

Each training run starts a new model and replaces the checkpoint when training finishes.

### 3. Generate text

```sh
uv run python inference.py
```

This loads `checkpoints/tiny_gpt.pt` and prints text generated from the default prompt, `ROMEO`. If the checkpoint is missing, run training first.

## Configuration

### Model and training

Edit `GPTConfig` and `TrainingConfig` in [config.py](config.py) to experiment with the model. The main defaults are:

| Setting | Default |
| --- | --- |
| Transformer layers (`num_layers`) | 6 |
| Attention heads (`num_heads`) | 6 |
| Embedding dimension (`embedding_dim`) | 384 |
| Context length (`context_length`) | 64 characters |
| Dropout (`dropout`) | 0.1 |
| Training steps (`max_steps`) | 2,000 |
| Batch size (`batch_size`) | 32 |
| Learning rate (`learning_rate`) | 0.001 |

Inference restores the model configuration saved in the checkpoint. Train again to use a changed architecture.

### Text generation

Edit these values in [inference.py](inference.py):

```python
PROMPT = "ROMEO"
MAX_NEW_TOKENS = 500
TEMPERATURE = 1.0
```

Each token is one character, so `MAX_NEW_TOKENS` controls how many characters are added to the prompt. Use a positive temperature: lower values concentrate sampling on more likely characters, while higher values make sampling more varied. The prompt must be nonempty and contain only characters from the training vocabulary.

## Project structure

| Path | Purpose |
| --- | --- |
| [model.py](model.py) | Attention, Transformer blocks, the language model, and generation. |
| [train.py](train.py) | Training loop, loss evaluation, and checkpoint saving. |
| [inference.py](inference.py) | Checkpoint loading and text generation. |
| [config.py](config.py) | Model settings, training settings, device selection, and paths. |
| [utils.py](utils.py) | Dataset loading, tokenization, batching, and evaluation helpers. |
| `data/` | Tiny Shakespeare text. |
| `checkpoints/` | Saved model checkpoint. |
| `images/` | Screenshots of training and inference. |

## Example runs

### Training

Dataset statistics, model size, loss updates, and the final training summary.

![Training output](images/train.png)

### Text generation

Sample output generated from the `ROMEO` prompt.

![Inference output](images/inference.png)

## Credits

This implementation is based on [Andrej Karpathy's GPT lecture on YouTube](https://www.youtube.com/watch?v=kCc8FmEb1nY), with code modifications made for this learning project. Credit to Andrej Karpathy for the lecture and its educational foundation.

The [Tiny Shakespeare dataset](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) is sourced from Karpathy's `char-rnn` repository.

## License

This project's code is licensed under the [MIT License](LICENSE).
