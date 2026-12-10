from dataclasses import dataclass
from pathlib import Path

import torch



SEED = 1337

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

DATA_PATH = BASE_DIR / "data" / "tiny_shakespeare.txt"

SPLIT_RATIO = 0.9

CHECKPOINT_PATH = BASE_DIR / "checkpoints" / "tiny_gpt.pt"



# GPT Model Configuration

@dataclass(frozen=True)
class GPTConfig:

    vocab_size: int

    embedding_dim: int = 384
    context_length: int = 64
    num_layers: int = 6
    num_heads: int = 6
    dropout: float = 0.1

    def __post_init__(self):

        if self.embedding_dim % self.num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads."
            )

    @property
    def head_dim(self) -> int:
        return self.embedding_dim // self.num_heads


# Training Configuration

@dataclass(frozen=True)
class TrainingConfig:

    max_steps: int = 2000
    batch_size: int = 32
    learning_rate: float = 1e-3

    eval_interval: int = 100
    eval_batches: int = 50

    weight_decay: float = 0.01
    max_norm_grad: float = 1.0