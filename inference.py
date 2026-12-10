import torch

from config import (
    SEED,
    DEVICE,
    CHECKPOINT_PATH,
    GPTConfig
)

from model import GPTLanguageModel

from utils import (
    build_token_mappings,
    prompt_to_tensor,
    decode
)



PROMPT = "ROMEO"

MAX_NEW_TOKENS = 500

TEMPERATURE = 1.0


def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError("Model checkpoint not found. Run train.py before running inference.py.")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)

    config = GPTConfig(
        **checkpoint["model_config"]
    )

    model = GPTLanguageModel(config)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    vocabulary = checkpoint["vocabulary"]

    return model, vocabulary


def main():
    torch.manual_seed(SEED)

    print(f"Using device: {DEVICE}")

    model, vocabulary = load_model()

    print("Model loaded successfully.")

    char_to_id, id_to_char = build_token_mappings(
        vocabulary
    )

    input_ids = prompt_to_tensor(
        prompt=PROMPT,
        char_to_id=char_to_id
    )

    generated_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE
    )

    generated_text = decode(
        token_ids=generated_ids[0].tolist(),
        id_to_char=id_to_char
    )

    print("\nGenerated Text")
    print("=" * 50)

    print(generated_text)

    print("=" * 50)


if __name__ == "__main__":

    main()