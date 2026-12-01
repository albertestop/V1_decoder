import torch
import torch.nn as nn


class PerceiverBlock(nn.Module):
    def __init__(
        self,
        hidden_dim=256,
        num_latents=128,
        num_heads=8,
        num_blocks=1,
        num_self_layers=4,
        dropout=0.1,
    ):
        super().__init__()

        assert hidden_dim % num_heads == 0

        self.num_latents = num_latents
        self.hidden_dim = hidden_dim

        # Learnable latent queries
        self.latents = nn.Parameter(
            torch.randn(1, num_latents, hidden_dim) * 0.02
        )

        # Repeating a block implements the original Perceiver pattern:
        # (cross-attention -> self-attention x num_self_layers) x num_blocks
        self.blocks = nn.ModuleList()

        for _ in range(num_blocks):
            cross_layer = nn.ModuleDict({
                "norm_q": nn.LayerNorm(hidden_dim),
                "norm_kv": nn.LayerNorm(hidden_dim),
                "attn": nn.MultiheadAttention(
                    hidden_dim, num_heads,
                    dropout=dropout, batch_first=True
                ),
                "norm_ff": nn.LayerNorm(hidden_dim),
                "ff": nn.Sequential(
                    nn.Linear(hidden_dim, 4 * hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(4 * hidden_dim, hidden_dim),
                    nn.Dropout(dropout),
                ),
            })

            self_layers = nn.ModuleList()
            for _ in range(num_self_layers):
                self_layers.append(nn.ModuleDict({
                "norm_attn": nn.LayerNorm(hidden_dim),
                "attn": nn.MultiheadAttention(
                    hidden_dim, num_heads,
                    dropout=dropout, batch_first=True
                ),
                "norm_ff": nn.LayerNorm(hidden_dim),
                "ff": nn.Sequential(
                    nn.Linear(hidden_dim, 4 * hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(4 * hidden_dim, hidden_dim),
                    nn.Dropout(dropout),
                ),
                }))

            self.blocks.append(nn.ModuleDict({
                "cross": cross_layer,
                "self_layers": self_layers,
            }))

    def forward(self, x, padding_mask=None):
        """
        x: (batch, input_tokens, hidden_dim)
        padding_mask: optional bool tensor of shape (batch, input_tokens),
            where True marks an input token to ignore.

        returns:
            z: (batch, num_latents, hidden_dim)
        """

        batch_size = x.shape[0]

        if padding_mask is not None:
            expected_shape = x.shape[:2]
            if padding_mask.shape != expected_shape:
                raise ValueError(
                    "Expected padding_mask shape "
                    f"{tuple(expected_shape)}, got {tuple(padding_mask.shape)}"
                )
            padding_mask = padding_mask.to(device=x.device, dtype=torch.bool)

        # Expand learnable latent array across batch
        z = self.latents.expand(batch_size, -1, -1)

        # Original Perceiver iteration:
        # cross-attention -> several latent self-attention layers.
        for block in self.blocks:
            cross_layer = block["cross"]

            # Latents attend to the input.
            q = cross_layer["norm_q"](z)
            kv = cross_layer["norm_kv"](x)
            attn_out, _ = cross_layer["attn"](
                q,
                kv,
                kv,
                key_padding_mask=padding_mask,
                need_weights=False,
            )
            z = z + attn_out
            z = z + cross_layer["ff"](cross_layer["norm_ff"](z))

            # Latents attend to one another.
            for self_layer in block["self_layers"]:
                q = self_layer["norm_attn"](z)
                attn_out, _ = self_layer["attn"](q, q, q)
                z = z + attn_out

                z = z + self_layer["ff"](self_layer["norm_ff"](z))

        return z
