"""Three-stream quality regression for 3D Gaussian splats."""

import torch
from torch import nn


def projection(width, hidden, dropout):
    return nn.Sequential(
        nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)
    )


def attention(hidden):
    return nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))


class StructuredGRGReadout(nn.Module):
    """Combine the full descriptor with attention over chain and closure statistics."""

    def __init__(self, hidden, dropout, gate_init):
        super().__init__()
        self.flat_proj = projection(16, hidden, dropout)
        self.group_proj = projection(8, hidden, dropout)
        self.type_embed = nn.Embedding(2, hidden)
        self.attn_score = attention(hidden)
        self.struct_norm = nn.LayerNorm(hidden)
        self.gate_logit = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, grg):
        flat = self.flat_proj(grg)
        groups = self.group_proj(grg.reshape(-1, 8)).reshape(len(grg), 2, -1)
        groups = groups + self.type_embed(torch.arange(2, device=grg.device))
        weights = self.attn_score(groups).squeeze(-1).softmax(dim=1)
        pooled = (groups * weights.unsqueeze(-1)).sum(dim=1)
        return flat + self.gate_logit.sigmoid() * self.struct_norm(pooled)


class GSIPQA(nn.Module):
    """Predict one score per sample from 12 views, native attributes and GRG."""

    def __init__(self, hidden_dim, dropout, attn_tau, pool_mix_init, grg_gate_init):
        super().__init__()
        self.attn_tau = attn_tau
        self.clip_proj = projection(768, hidden_dim, dropout)
        self.native_proj = projection(129, hidden_dim, dropout)
        self.grg_proj = StructuredGRGReadout(hidden_dim, dropout, grg_gate_init)
        self.view_embed = nn.Embedding(12, hidden_dim)
        self.token_fuse = projection(3 * hidden_dim, hidden_dim, dropout)
        self.attn_score = attention(hidden_dim)
        self.pool_mix_logit = nn.Parameter(torch.tensor(float(pool_mix_init)))
        self.regressor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, clip, native, grg):
        batch, views, _ = clip.shape
        appearance = self.clip_proj(clip.flatten(0, 1)).reshape(batch, views, -1)
        attributes = self.native_proj(native)[:, None, :].expand(-1, views, -1)
        geometry = self.grg_proj(grg)[:, None, :].expand(-1, views, -1)
        tokens = self.token_fuse(torch.cat([appearance, attributes, geometry], dim=-1))
        tokens = tokens + self.view_embed(torch.arange(views, device=clip.device))
        weights = (self.attn_score(tokens).squeeze(-1) / self.attn_tau).softmax(dim=1)
        weighted = (tokens * weights.unsqueeze(-1)).sum(dim=1)
        alpha = self.pool_mix_logit.sigmoid()
        pooled = alpha * tokens.mean(dim=1) + (1 - alpha) * weighted
        return self.regressor(pooled).squeeze(-1)
