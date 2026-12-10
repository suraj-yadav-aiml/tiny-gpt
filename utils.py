from urllib.request import urlretrieve

import torch
import torch.nn as nn

from config import (
    DATA_URL,
    DATA_PATH,
    SPLIT_RATIO,
    DEVICE
)



def load_dataset() -> str:
    """Download Shakespeare text if it does not exist."""

    DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not DATA_PATH.exists():

        print("Downloading Shakespeare dataset...")

        urlretrieve(DATA_URL, DATA_PATH)

        print("Dataset downloaded successfully.")

    return DATA_PATH.read_text(encoding="utf-8")


def build_vocabulary(text: str) -> list[str]:
    """Build a sorted list of unique characters."""

    return sorted(set(text))


def build_token_mappings(vocabulary: list[str]):
    """Create character-to-ID and ID-to-character mappings."""

    char_to_id = {
        char: token_id
        for token_id, char in enumerate(vocabulary)
    }

    id_to_char = {
        token_id: char
        for char, token_id in char_to_id.items()
    }

    return char_to_id, id_to_char


def encode(text: str, char_to_id: dict[str, int]):
    return [char_to_id[char] for char in text]


def decode(token_ids: list[int], id_to_char: dict[int, str]):
    return "".join(id_to_char[token_id] for token_id in token_ids)


def prepare_dataset(
    text: str,
    char_to_id: dict[str, int]
) -> dict[str, torch.Tensor]:

    """Encode text and create train-validation splits."""

    input_ids = torch.tensor(
        encode(text, char_to_id),
        dtype=torch.long
    )

    split_index = int(
        len(input_ids) * SPLIT_RATIO
    )

    dataset_split = {
        "train": input_ids[:split_index],
        "val": input_ids[split_index:]
    }

    return dataset_split



# Prepare Batches for Next-Token Prediction

def get_batch(
    dataset_split: dict[str, torch.Tensor],
    split: str,
    batch_size: int,
    context_length: int,
    *,
    generator: torch.Generator | None = None
):
    """Sample input-target sequences from the dataset."""

    if split not in dataset_split:
        raise ValueError(f"Unknown dataset split: {split}")

    source = dataset_split[split]

    # Shape: (B, 1)
    start_indices = torch.randint(
        low=0,
        high=len(source) - context_length,
        size=(batch_size, 1),
        generator=generator
    )

    # Shape: (T + 1,)
    offset = torch.arange(context_length + 1)

    # Shape: (B, T + 1)
    window_indices = start_indices + offset

    window = source[window_indices]

    # Shape: (B, T)
    input_ids = window[:, :-1]

    # Shape: (B, T)
    target_ids = window[:, 1:]

    return (
        input_ids.to(DEVICE),
        target_ids.to(DEVICE)
    )


# Estimate Training and Validation Loss
@torch.inference_mode()
def estimate_loss(
    model: nn.Module,
    dataset_split: dict[str, torch.Tensor],
    batch_size: int,
    context_length: int,
    eval_batches: int = 50,
    *,
    generator: torch.Generator | None = None
):

    """Estimate average loss over randomly sampled batches."""

    was_training = model.training

    model.eval()

    results = {}

    try:

        for split in ("train", "val"):

            losses = []

            for _ in range(eval_batches):

                input_ids, target_ids = get_batch(
                    dataset_split=dataset_split,
                    split=split,
                    batch_size=batch_size,
                    context_length=context_length,
                    generator=generator
                )

                _, loss = model(
                    input_ids,
                    target_ids
                )

                losses.append(loss.item())

            results[split] = sum(losses) / len(losses)

    finally:

        model.train(was_training)

    return results



# Convert Text Prompt into Tensor
def prompt_to_tensor(
    prompt: str,
    char_to_id: dict[str, int]
) -> torch.Tensor:

    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    token_ids = encode(prompt, char_to_id)

    return torch.tensor(
        token_ids,
        dtype=torch.long,
        device=DEVICE
    ).unsqueeze(dim=0)


def print_model_summary(model: nn.Module):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\nModel Summary")
    print("-" * 40)

    print(f"Total parameters:     {total_parameters:,}")
    print(f"Trainable parameters: {trainable_parameters:,}")
    print(f"Parameters (M):       {total_parameters / 1e6:.3f}M")

    print("-" * 40)