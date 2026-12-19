import torch
from torch import nn


class HierarchicalPromptModule(nn.Module):
    """
    Builds prompt tokens from tokenizer outputs of all (service, metric) channels.

    Level 1 (intra-service): self-attention across the M metric channels at each
    patch index, residual + LayerNorm, mean over metrics, then attention-pool over
    patches onto K_s learned queries -> service prompts.

    Level 2 (inter-service): self-attention across per-service summaries (masking
    out inactive services, optional additive adjacency bias), then attention-pool
    onto K_g learned queries -> global prompts.

    Input:  E (B, S, M, P, D), service_mask (B, S) bool (True = active)
    Output: service_prompts (B, S, K_s, D), global_prompts (B, K_g, D)
    """

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        k_s: int = 4,
        k_g: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.k_s = k_s
        self.k_g = k_g

        # ---- Level 1: intra-service ----
        self.metric_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.metric_norm = nn.LayerNorm(dim)

        if k_s > 0:
            self.service_queries = nn.Parameter(torch.randn(k_s, dim) * 0.02)
            self.service_pool_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
            self.service_pool_norm = nn.LayerNorm(dim)
            self.service_proj = nn.Linear(dim, dim)
            # Near-zero, not zero, init: a zero weight would block upstream gradients.
            nn.init.normal_(self.service_proj.weight, std=1e-3)
            nn.init.zeros_(self.service_proj.bias)

        # ---- Level 2: inter-service ----
        self.service_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.service_norm = nn.LayerNorm(dim)

        if k_g > 0:
            self.global_queries = nn.Parameter(torch.randn(k_g, dim) * 0.02)
            self.global_pool_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
            self.global_pool_norm = nn.LayerNorm(dim)
            self.global_proj = nn.Linear(dim, dim)
            nn.init.normal_(self.global_proj.weight, std=1e-3)
            nn.init.zeros_(self.global_proj.bias)

    def forward(
        self,
        E: torch.Tensor,
        service_mask: torch.Tensor,
        adj_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, M, P, D = E.shape
        _device, dtype = E.device, E.dtype

        # ---- Level 1: intra-service self-attention over metrics, per patch ----
        x = E.reshape(B * S * P, M, D)
        attn_out, _ = self.metric_attn(x, x, x)
        x = self.metric_norm(x + attn_out)
        x = x.mean(dim=1)  # mean over metrics -> (B*S*P, D)
        x = x.reshape(B, S, P, D)

        service_summary = x.mean(dim=2)  # (B, S, D)

        if self.k_s > 0:
            pool_in = x.reshape(B * S, P, D)
            queries = self.service_queries.unsqueeze(0).expand(B * S, -1, -1)
            pooled, _ = self.service_pool_attn(queries, pool_in, pool_in)
            pooled = self.service_pool_norm(pooled)
            pooled = self.service_proj(pooled)
            service_prompts = pooled.reshape(B, S, self.k_s, D)
            service_prompts = service_prompts * service_mask.to(dtype).view(B, S, 1, 1)
        else:
            service_prompts = E.new_zeros(B, S, 0, D)

        # ---- Level 2: inter-service self-attention over service summaries ----
        key_padding_mask = ~service_mask  # True = ignore
        attn_out, _ = self.service_attn(
            service_summary,
            service_summary,
            service_summary,
            key_padding_mask=key_padding_mask,
            attn_mask=adj_bias,
        )
        service_ctx = self.service_norm(service_summary + attn_out)

        if self.k_g > 0:
            queries = self.global_queries.unsqueeze(0).expand(B, -1, -1)
            pooled, _ = self.global_pool_attn(
                queries,
                service_ctx,
                service_ctx,
                key_padding_mask=key_padding_mask,
            )
            pooled = self.global_pool_norm(pooled)
            global_prompts = self.global_proj(pooled)
        else:
            global_prompts = E.new_zeros(B, 0, D)

        return service_prompts, global_prompts
