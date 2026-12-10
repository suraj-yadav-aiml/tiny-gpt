# Tiny GPT

A simple implementation of a GPT-style decoder-only Transformer in PyTorch, built for learning. The focus is on understanding how the model works rather than optimizing performance.

The model trains on Tiny Shakespeare and learns to predict the next character. After training, it can generate Shakespeare-style text from a prompt.

It includes character and positional embeddings, causal multi-head self-attention, feed-forward layers, layer normalization, and residual connections.

## How to run

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/), then follow the steps below. The project uses Python 3.12, as specified in `.python-version`.

### 1. Set up the project

```sh
git clone https://github.com/suraj-yadav-aiml/tiny-gpt.git
cd tiny-gpt
uv sync
```

This creates a `.venv` virtual environment and installs the project dependencies using `pyproject.toml` and `uv.lock`. You do not need to activate the environment manually when using `uv run`.

The model automatically uses CUDA when available and falls back to CPU. Training on CPU will be slower.

### 2. Train the model

```sh
uv run python train.py
```

The script loads `data/tiny_shakespeare.txt`, downloading it if missing, and prints training and validation losses. At the end, it saves the model and vocabulary to `checkpoints/tiny_gpt.pt`.

Change the model size and training settings in `config.py`. The defaults use 6 layers, 6 attention heads, a 64-character context window, and 2,000 training steps.

### 3. Generate text

```sh
uv run python inference.py
```

Inference loads `checkpoints/tiny_gpt.pt`. If the checkpoint is missing, run training first. Training again replaces the checkpoint.

Edit `PROMPT`, `MAX_NEW_TOKENS`, and `TEMPERATURE` in `inference.py` to change generation. The default prompt is `ROMEO`, with 500 new characters. Prompts must use characters from the training vocabulary.

## Example runs

Training:

![Training output](images/train.png)

Text generation:

![Inference output](images/inference.png)

## Credits

This GPT implementation is based on [Andrej Karpathy's YouTube lecture](https://www.youtube.com/watch?v=kCc8FmEb1nY), with code modifications made for this learning project.

## License

[MIT](LICENSE)
