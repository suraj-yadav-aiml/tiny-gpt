import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GPTConfig


class CausalSelfAttention(nn.Module):

    def __init__(self, config: GPTConfig):

        super().__init__()

        self.query = nn.Linear(
            config.embedding_dim,
            config.head_dim
        )

        self.key = nn.Linear(
            config.embedding_dim,
            config.head_dim
        )

        self.value = nn.Linear(
            config.embedding_dim,
            config.head_dim
        )

        self.scale = config.head_dim ** -0.5

        self.attention_dropout = nn.Dropout(config.dropout)

        # Lower triangular mask to prevent future-token access.
        causal_mask = torch.ones(
            config.context_length,
            config.context_length,
            dtype=torch.bool
        ).tril()

        self.register_buffer(
            "causal_mask",
            causal_mask,
            persistent=False
        )

    def forward(self, x: torch.Tensor):

        seq_len = x.size(1)

        # Shape: (B, T, head_dim)
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Scaled dot-product attention.
        # Shape: (B, T, T)
        attention_scores = (
            Q @ K.transpose(-2, -1)
        ) * self.scale

        # Prevent tokens from attending to future tokens.
        attention_scores = attention_scores.masked_fill(
            ~self.causal_mask[:seq_len, :seq_len],
            float("-inf")
        )

        attention_weights = F.softmax(
            attention_scores,
            dim=-1
        )

        attention_weights = self.attention_dropout(
            attention_weights
        )

        # Shape: (B, T, head_dim)
        output = attention_weights @ V

        return output



class MultiHeadAttention(nn.Module):

    def __init__(self, config: GPTConfig):

        super().__init__()

        self.heads = nn.ModuleList([
            CausalSelfAttention(config)
            for _ in range(config.num_heads)
        ])

        self.output_projection = nn.Linear(
            config.embedding_dim,
            config.embedding_dim
        )

        self.output_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor):

        # Each head produces (B, T, head_dim).
        head_output = [
            head(x)
            for head in self.heads
        ]

        # Shape: (B, T, embedding_dim)
        combined_output = torch.cat(
            head_output,
            dim=-1
        )

        output = self.output_projection(combined_output)

        output = self.output_dropout(output)

        return output



class FeedForwardNetwork(nn.Module):

    def __init__(self, config: GPTConfig):

        super().__init__()

        embed_dim = config.embedding_dim

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(config.dropout)
        )

    def forward(self, x: torch.Tensor):

        return self.ffn(x)



class TransformerBlock(nn.Module):

    def __init__(self, config: GPTConfig):

        super().__init__()

        self.layer_norm_1 = nn.LayerNorm(
            config.embedding_dim
        )

        self.mha = MultiHeadAttention(config)

        self.layer_norm_2 = nn.LayerNorm(
            config.embedding_dim
        )

        self.ffn = FeedForwardNetwork(config)

    def forward(self, x: torch.Tensor):

        # Pre-normalization + attention + residual connection.
        x = x + self.mha(
            self.layer_norm_1(x)
        )

        # Pre-normalization + FFN + residual connection.
        x = x + self.ffn(
            self.layer_norm_2(x)
        )

        return x



class GPTLanguageModel(nn.Module):

    def __init__(self, config: GPTConfig):

        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embedding_dim
        )

        self.positional_embedding = nn.Embedding(
            num_embeddings=config.context_length,
            embedding_dim=config.embedding_dim
        )

        self.embedding_dropout = nn.Dropout(config.dropout)

        self.transformer_blocks = nn.Sequential(*[
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        self.final_layer_norm = nn.LayerNorm(
            config.embedding_dim
        )

        self.lm_head = nn.Linear(
            in_features=config.embedding_dim,
            out_features=config.vocab_size
        )

        # Initialize model weights.
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module):

        if isinstance(module, (nn.Linear, nn.Embedding)):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if (
                isinstance(module, nn.Linear)
                and module.bias is not None
            ):
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_ids: torch.Tensor | None = None
    ):

        # input_ids:  (B, T)
        # target_ids: (B, T)

        seq_len = input_ids.size(1)

        if seq_len > self.config.context_length:
            raise ValueError(
                "Input sequence exceeds the context length."
            )

        # Shape: (B, T, embedding_dim)
        token_embedding = self.token_embedding(input_ids)

        positions = torch.arange(
            seq_len,
            device=input_ids.device
        )

        # Shape: (T, embedding_dim)
        positional_embedding = self.positional_embedding(
            positions
        )

        # Combine token and positional information.
        x = self.embedding_dropout(
            token_embedding + positional_embedding
        )

        x = self.transformer_blocks(x)

        x = self.final_layer_norm(x)

        # Shape: (B, T, vocab_size)
        logits = self.lm_head(x)

        loss = None

        if target_ids is not None:

            loss = F.cross_entropy(
                input=logits.reshape(-1, logits.size(-1)),
                target=target_ids.reshape(-1)
            )

        return logits, loss

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0
    ) -> torch.Tensor:

        """Autoregressively generate new tokens."""

        # Preserve the original model mode.
        was_training = self.training
        self.eval()

        try:

            for _ in range(max_new_tokens):

                # Keep only the most recent context window.
                context = input_ids[
                    :, -self.config.context_length:
                ]

                # Shape: (B, T, vocab_size)
                logits, _ = self(context)

                # Select the logits of the last token.
                # Shape: (B, vocab_size)
                next_token_logits = logits[:, -1, :]

                next_token_logits = (
                    next_token_logits / temperature
                )

                probabilities = F.softmax(
                    next_token_logits,
                    dim=-1
                )

                # Sample the next token.
                # Shape: (B, 1)
                next_token_id = torch.multinomial(
                    probabilities,
                    num_samples=1
                )

                # Append the generated token.
                input_ids = torch.cat(
                    [input_ids, next_token_id],
                    dim=-1
                )

        finally:
            # Restore the original model mode.
            self.train(was_training)

        return input_ids