from dataclasses import asdict
from datetime import timedelta
from time import perf_counter

import torch
import torch.nn as nn
from tqdm import tqdm

from config import (
    SEED,
    DEVICE,
    CHECKPOINT_PATH,
    GPTConfig,
    TrainingConfig
)

from model import GPTLanguageModel

from utils import (
    load_dataset,
    build_vocabulary,
    build_token_mappings,
    prepare_dataset,
    get_batch,
    estimate_loss,
    print_model_summary
)


def main():

    torch.manual_seed(SEED)

    print(f"Using device: {DEVICE}")


    # Load and Prepare Dataset
    text = load_dataset()

    vocabulary = build_vocabulary(text)

    char_to_id, _ = build_token_mappings(vocabulary)

    dataset_split = prepare_dataset(
        text=text,
        char_to_id=char_to_id
    )

    vocab_size = len(vocabulary)

    print(f"Total characters:      {len(text):,}")
    print(f"Vocabulary size:       {vocab_size}")
    print(f"Training characters:   {len(dataset_split['train']):,}")
    print(f"Validation characters: {len(dataset_split['val']):,}")


    # Initialize Configurations

    config = GPTConfig(
        vocab_size=vocab_size
    )

    training_config = TrainingConfig()


    # Initialize GPT Model
    model = GPTLanguageModel(
        config=config
    ).to(DEVICE)

    print_model_summary(model)

    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay
    )

    training_history = {
        "step": [],
        "train_loss": [],
        "val_loss": []
    }

    eval_generator = torch.Generator().manual_seed(SEED + 1)

    def record_evaluation(step: int):

        losses = estimate_loss(
            model=model,
            dataset_split=dataset_split,
            batch_size=training_config.batch_size,
            context_length=config.context_length,
            eval_batches=training_config.eval_batches,
            generator=eval_generator
        )

        training_history["step"].append(step)

        training_history["train_loss"].append(
            losses["train"]
        )

        training_history["val_loss"].append(
            losses["val"]
        )

        tqdm.write(
            f"Step: {step:5d} | "
            f"Train loss: {losses['train']:.4f} | "
            f"Val loss: {losses['val']:.4f}"
        )

        return losses


    print("\nStarting training...\n")

    model.train()

    # Wait for any pending CUDA operations.
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)

    start_time = perf_counter()

    # Evaluate the model before training.
    losses = record_evaluation(step=0)

    with tqdm(
        iterable=range(1, training_config.max_steps + 1),
        desc="Training GPT",
        total=training_config.max_steps,
        unit="step",
        dynamic_ncols=True,
        colour="green"
    ) as progress_bar:

        progress_bar.set_postfix(
            train_loss=f"{losses['train']:.4f}",
            val_loss=f"{losses['val']:.4f}"
        )

        for step in progress_bar:

            # Sample a training batch.
            input_ids, target_ids = get_batch(
                dataset_split=dataset_split,
                split="train",
                batch_size=training_config.batch_size,
                context_length=config.context_length
            )

            # Clear gradients from the previous step.
            optimizer.zero_grad(set_to_none=True)

            # Forward pass.
            _, loss = model(
                input_ids,
                target_ids
            )

            # Backward pass.
            loss.backward()

            # Prevent excessively large gradients.
            nn.utils.clip_grad_norm_(
                parameters=model.parameters(),
                max_norm=training_config.max_norm_grad
            )

            # Update model parameters.
            optimizer.step()

            # Periodically evaluate the model.
            if (
                step % training_config.eval_interval == 0
                or step == training_config.max_steps
            ):

                losses = record_evaluation(step=step)

                # Update the progress bar with evaluated losses.
                progress_bar.set_postfix(
                    train_loss=f"{losses['train']:.4f}",
                    val_loss=f"{losses['val']:.4f}"
                )


    # Calculate Total Training Time

    # Ensure all GPU operations have completed.
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)

    end_time = perf_counter()

    total_training_time = end_time - start_time

    formatted_time = str(
        timedelta(seconds=int(total_training_time))
    )

    print("\nTraining completed successfully.")

    print("\nTraining Summary")
    print("-" * 50)

    print(f"Total training steps: {training_config.max_steps:,}")
    print(f"Final training loss:  {training_history['train_loss'][-1]:.4f}")
    print(f"Final validation loss: {training_history['val_loss'][-1]:.4f}")
    print(f"Total training time:  {formatted_time}")
    print(f"Total time (seconds): {total_training_time:.2f}")
    print(f"Average steps/sec:    {training_config.max_steps / total_training_time:.2f}")

    print("-" * 50)


    # Save Model Checkpoint
    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "model_config": asdict(config),
        "model_state_dict": model.state_dict(),
        "vocabulary": vocabulary,
        "training_history": training_history,
        "training_time": total_training_time
    }

    torch.save(
        checkpoint,
        CHECKPOINT_PATH
    )

    print(f"\nCheckpoint saved to: {CHECKPOINT_PATH}")


if __name__ == "__main__":

    main()