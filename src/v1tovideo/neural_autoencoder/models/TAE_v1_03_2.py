from __future__ import annotations

import torch
from torch import nn
import numpy as np


class TAE_v1_03_2(nn.Module):
    """
    Like TAE_v1_01_1, but on every forward pass it removes a new random
    subset of neuron IDs after applying a fixed random input permutation.

    The decoder receives an ID embedding for every removed token and restores
    retained and re-added latents to their positions in that fixed permutation.
    """

    def __init__(
        self,
        token_dim: int,
        latent_dim: int,
        hidden_dim: int,
        latent_num_tokens: int,
        nhead: int = 4,
        num_layers: int = 2,
        num_tokens: int | None = None,
        t_input_dropout: float = 0.0,
        trans_dropout: float = 0.1,
        head_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.outputs = ['logit', 'value', 'value']
        self.token_dim = int(token_dim)
        self.num_tokens = int(num_tokens) if num_tokens is not None else None
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_num_tokens = int(latent_num_tokens)

        self._last_num_tokens: int | None = None
        self._last_keep_mask: torch.Tensor | None = None
        self._last_removed_ids: torch.Tensor | None = None
        self._last_output_ids: torch.Tensor | None = None
        self._last_padding_mask: torch.Tensor | None = None

        self.register_buffer("perm", torch.randperm(self.num_tokens))   # fixed randon input order

        self.id_embedding = nn.Embedding(self.num_tokens, hidden_dim)
        self.time_proj = nn.Linear(1, hidden_dim)
        self.rec_proj = nn.Linear(1, hidden_dim)

        self.time_input_dropout = nn.Dropout(p=t_input_dropout)
        self.fusion_proj = nn.Sequential(
            nn.LayerNorm(3 * hidden_dim),
            nn.Linear(3 * hidden_dim, hidden_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            batch_first=True,
            dropout=trans_dropout,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.to_latent = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        num_removed = self.num_tokens - self.latent_num_tokens
        self.readd_tokens = nn.Parameter(torch.randn(1, num_removed, latent_dim) * 0.02)
        # Every decoder position receives the ID of the neuron it must
        # reconstruct, whether that token was retained or re-added.
        self.decoder_id_embedding = nn.Embedding(self.num_tokens, latent_dim)

        readdition_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=nhead,
            batch_first=True,
            dropout=trans_dropout,
        )
        self.readd_transform = nn.TransformerEncoder(
            readdition_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            batch_first=True,
            dropout=trans_dropout,
        )
        self.decoder = nn.TransformerEncoder(
            decoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.head_dropout = nn.Dropout(head_dropout)
        self.id_head = nn.Linear(hidden_dim, self.num_tokens)
        self.time_head = nn.Linear(hidden_dim, 1)
        self.rec_head = nn.Linear(hidden_dim, 1)

    def encode_sc(self, x, padding_mask):
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [B, N, D], got {tuple(x.shape)}")
        if int(x.shape[2]) != self.token_dim:
            raise ValueError(f"Expected token_dim={self.token_dim}, got {tuple(x.shape)}")
        if int(x.shape[1]) != self.num_tokens:
            raise ValueError(f"Expected num_tokens={self.num_tokens}, got {tuple(x.shape)}")
        if padding_mask is None:
            raise ValueError("Got None for padding_mask")

    def encode(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.encode_sc(x, padding_mask)

        perm = self.perm.unsqueeze(0).expand(x.shape[0], -1)
        x = x.gather(1, perm.unsqueeze(-1).expand_as(x))
        padding_mask = padding_mask.gather(1, perm)
        self._last_padding_mask = padding_mask
        self._last_num_tokens = int(x.shape[1])

        ids = x[..., 0].long()
        self._last_output_ids = ids
        time = x[..., 1].unsqueeze(-1)
        recording = x[..., 2].unsqueeze(-1)

        id_emb = self.id_embedding(ids)
        t_proj = self.time_input_dropout(self.time_proj(time))
        rec_proj = self.rec_proj(recording)
        encoded = self.fusion_proj(torch.cat([id_emb, t_proj, rec_proj], dim=-1))
        encoded = self.encoder(encoded, src_key_padding_mask=padding_mask)
        z = self.to_latent(encoded)

        # One random ID subset is used for this whole forward call.  Selecting
        # by ID (rather than by sequence position) makes the missing neurons
        # independent of the fixed input permutation.
        num_removed = self.num_tokens - self.latent_num_tokens
        removed_id_set = torch.randperm(self.num_tokens, device=x.device)[:num_removed]
        remove_mask = (ids.unsqueeze(-1) == removed_id_set).any(dim=-1)
        keep_mask = ~remove_mask

        if not torch.all(keep_mask.sum(dim=1) == self.latent_num_tokens):
            raise ValueError(
                "Each input must contain every neuron ID exactly once to select "
                "a fixed-size subset by ID."
            )

        self._last_keep_mask = keep_mask
        self._last_removed_ids = ids[remove_mask].reshape(x.shape[0], num_removed)
        return z[keep_mask].reshape(x.shape[0], self.latent_num_tokens, z.shape[-1])

    def decode(
        self,
        z: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._last_keep_mask is None or self._last_output_ids is None:
            raise ValueError("decode requires encode to be called first")

        readdition_init = self.readd_tokens.expand(z.shape[0], -1, -1)
        readdition = self.readd_transform(readdition_init)

        x = z.new_empty(z.shape[0], self.num_tokens, z.shape[-1])
        x[self._last_keep_mask] = z.reshape(-1, z.shape[-1])
        x[~self._last_keep_mask] = readdition.reshape(-1, z.shape[-1])
        x = x + self.decoder_id_embedding(self._last_output_ids)
        x = self.from_latent(x)

        decoder_padding_mask = self._last_padding_mask if padding_mask is not None else None
        x = self.decoder(x, src_key_padding_mask=decoder_padding_mask)
        id_logits = self.id_head(x)
        time_pred = self.time_head(self.head_dropout(x))
        rec_pred = self.rec_head(x)
        return id_logits, time_pred, rec_pred

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        latents = self.encode(x, padding_mask=padding_mask)
        id_logits, time_pred, rec_pred = self.decode(latents, padding_mask=padding_mask)
        return id_logits, time_pred, rec_pred, latents

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        dtype = x.dtype
        id_logits, time_pred, rec_pred, _ = self(x, padding_mask=padding_mask)
        id_pred = id_logits.argmax(dim=-1).to(dtype=dtype)
        preds = torch.stack(
            (id_pred, time_pred.squeeze(-1).to(dtype=dtype), rec_pred.squeeze(-1).to(dtype=dtype)),
            dim=-1,
        )
        if was_training:
            self.train()
        return preds.masked_fill(self._last_padding_mask.unsqueeze(-1), 0.0)
