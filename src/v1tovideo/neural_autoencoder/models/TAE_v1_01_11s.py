from __future__ import annotations

import torch
from torch import nn
import numpy as np


class TAE_v1_01_11s(nn.Module):
    """

        Like TAE_v1_01_11 but:
        -> symmetric projection to get input tokens back
            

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
        perm = torch.randperm(self.num_tokens)
        self.register_buffer("perm", perm)
        self.register_buffer("keep", perm[:self.latent_num_tokens].clone())

        self.id_embedding = nn.Embedding(num_tokens, hidden_dim)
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

        self.first_hidden_tokens = max(
            4 * self.latent_num_tokens,
            self.num_tokens // 8,
        )

        self.second_hidden_tokens = max(
            2 * self.latent_num_tokens,
            self.num_tokens // 16,
        )
        self.latent_token_proj = nn.Sequential(
            nn.Linear(self.num_tokens, self.first_hidden_tokens),
            nn.GELU(),
            nn.Linear(self.first_hidden_tokens, self.second_hidden_tokens),
            nn.GELU(),
            nn.Linear(self.second_hidden_tokens, self.latent_num_tokens),
        )
        self.from_latent_token_proj = nn.Sequential(
            nn.Linear(self.latent_num_tokens, self.second_hidden_tokens),
            nn.GELU(),
            nn.Linear(self.second_hidden_tokens, self.first_hidden_tokens),
            nn.GELU(),
            nn.Linear(self.first_hidden_tokens, self.num_tokens),
        )

        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.readd_tokens = nn.Parameter(torch.randn(1, self.num_tokens - self.latent_num_tokens, self.latent_dim) * 0.02)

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

        self.id_head = nn.Linear(hidden_dim, num_tokens)
        self.time_head = nn.Linear(hidden_dim, 1)
        self.rec_head = nn.Linear(hidden_dim, 1)

    def encode_sc(self, x, padding_mask):
        if x.ndim != 3:
            raise ValueError(f"Expected input shape [B, N, D], got {tuple(x.shape)}")
        if int(x.shape[2]) != self.token_dim:
            raise ValueError(
                f"Expected token_dim={self.token_dim}, got {tuple(x.shape)}"
            )
        if self.num_tokens is not None and int(x.shape[1]) != self.num_tokens:
            raise ValueError(f"Expected num_tokens={self.num_tokens}, got {tuple(x.shape)}")

        if padding_mask is None:
            raise ValueError(f"Got None for padding_mask")

    def encode(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.encode_sc(x, padding_mask)
        
        perm = self.perm.unsqueeze(0).expand(x.shape[0], -1)
        x = x.gather(1, perm.unsqueeze(-1).expand_as(x))
        padding_mask = padding_mask.gather(1, perm)

        self._last_num_tokens = int(x.shape[1])

        id = x[..., 0].long()
        time = x[..., 1].unsqueeze(-1)
        recording = x[..., 2].unsqueeze(-1)


        id_emb = self.id_embedding(id)  # A dictionary where each token has a trainable vector to identify it
        t_proj = self.time_proj(time)   # Project them into the same embedding space
        rec_proj = self.rec_proj(recording) # You want each token to become a single vector that encodes:what (id)when (time)value (recording)

        t_proj = self.time_input_dropout(t_proj)

        x = torch.cat([id_emb, t_proj, rec_proj], dim=-1)
        x = self.fusion_proj(x)

        x = self.encoder(x, src_key_padding_mask=padding_mask)

        z = self.to_latent(x)

        z = self.to_latent_token_proj(z.transpose(1, 2)).transpose(1, 2)

        return z

    def decode(
        self,
        z: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:

        x = self.from_latent_token_proj(z.transpose(1, 2)).transpose(1, 2)

        x = self.from_latent(x)

        x = self.decoder(x, src_key_padding_mask=padding_mask)


        id_logits = self.id_head(x)         # classification over IDs
        time_pred = self.time_head(self.head_dropout(x))       # regression
        rec_pred = self.rec_head(x)         # regression

        return id_logits, time_pred, rec_pred

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latents = self.encode(x, padding_mask=padding_mask)
        id_logits, time_pred, rec_pred = self.decode(latents, padding_mask=padding_mask)
        return id_logits, time_pred, rec_pred, latents

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        was_training = self.training
        self.eval()
        dtype = x.dtype
        out = self(x, padding_mask=padding_mask)
        id_logits, time_pred, rec_pred, _ = out

        id_pred = id_logits.argmax(dim=-1).to(dtype=dtype)
        preds = torch.stack(
            (id_pred, time_pred.squeeze(-1).to(dtype=dtype), rec_pred.squeeze(-1).to(dtype=dtype)),
            dim=-1,
        )
        if was_training:
            self.train()
        return preds.masked_fill(padding_mask.unsqueeze(-1), 0.0)
