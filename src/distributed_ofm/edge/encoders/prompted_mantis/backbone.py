import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .hierarchical_prompt import HierarchicalPromptModule


class PromptedMantis(nn.Module):
    """
    Recomposed forward pass around a frozen Mantis-8M backbone with Gen-P-Tuning-style
    hierarchical prompt injection (arXiv:2411.12824).

    The backbone is frozen but gradients flow through it. With `use_prompts=False`
    or K_s = K_g = 0 it reproduces vanilla Mantis exactly.

    Input:  x (B, S, M, T)
    Output: (B, S, M, D) — per-channel CLS embeddings, prompts discarded
    """

    def __init__(
        self,
        net: nn.Module,
        prompt_module: HierarchicalPromptModule,
        chunk_size: int = 64,
        use_prompts: bool = True,
        use_prompt_pos_embed: bool = True,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.net = net
        self.prompt_module = prompt_module
        self.chunk_size = chunk_size
        self.use_prompts = use_prompts
        self.use_checkpoint = use_checkpoint

        self.net.requires_grad_(False)
        self.net.eval()

        total_k = prompt_module.k_s + prompt_module.k_g
        if use_prompt_pos_embed and total_k > 0:
            self.prompt_pos_embed = nn.Parameter(torch.zeros(total_k, net.hidden_dim))
        else:
            self.register_parameter("prompt_pos_embed", None)

    def train(self, mode: bool = True):
        super().train(mode)
        self.net.eval()  # always, regardless of outer mode
        return self

    def _trunk_chunk(self, tokens_chunk: torch.Tensor, prompts_chunk: torch.Tensor | None) -> torch.Tensor:
        vit = self.net.vit_unit
        n = tokens_chunk.shape[0]

        cls = vit.cls_token.view(1, 1, -1).expand(n, 1, -1)
        seq = torch.cat([cls, tokens_chunk], dim=1)  # (n, 1+P, D)
        seq = vit.pos_encoder(seq.transpose(0, 1)).transpose(0, 1)  # PE over [CLS; patches] only

        if prompts_chunk is not None:
            seq = torch.cat([seq[:, :1], prompts_chunk, seq[:, 1:]], dim=1)

        h = vit.transformer(seq)
        out = h[:, 0]

        if self.net.pre_training:
            out = self.net.prj(out)
        return out

    def _compose_prompts(self, service_prompts: torch.Tensor, global_prompts: torch.Tensor, M: int) -> torch.Tensor | None:
        B, S, k_s, D = service_prompts.shape
        k_g = global_prompts.shape[1]
        if k_s + k_g == 0:
            return None

        service_prompts = service_prompts.unsqueeze(2).expand(B, S, M, k_s, D)
        global_prompts = global_prompts.view(B, 1, 1, k_g, D).expand(B, S, M, k_g, D)
        prompts = torch.cat([service_prompts, global_prompts], dim=3)  # (B, S, M, k_s+k_g, D)
        prompts = prompts.reshape(B * S * M, k_s + k_g, D)

        if self.prompt_pos_embed is not None:
            prompts = prompts + self.prompt_pos_embed
        return prompts

    def forward(
        self,
        x: torch.Tensor,
        service_mask: torch.Tensor | None = None,
        adj_bias: torch.Tensor | None = None,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        B, S, M, T = x.shape
        chunk_size = chunk_size or self.chunk_size
        device = x.device

        if service_mask is None:
            service_mask = torch.ones(B, S, dtype=torch.bool, device=device)

        x_flat = x.reshape(B * S * M, 1, T)
        if T != self.net.seq_len:
            x_flat = F.interpolate(x_flat, size=self.net.seq_len, mode="linear", align_corners=False)

        with torch.no_grad():
            tokens = torch.cat(
                [self.net.tokgen_unit(chunk) for chunk in x_flat.split(chunk_size)], dim=0
            )  # (N, P, D)

        P, D = tokens.shape[1], tokens.shape[2]

        prompts = None
        if self.use_prompts:
            E = tokens.view(B, S, M, P, D)
            service_prompts, global_prompts = self.prompt_module(E, service_mask, adj_bias=adj_bias)
            prompts = self._compose_prompts(service_prompts, global_prompts, M)

        token_chunks = tokens.split(chunk_size)
        prompt_chunks = prompts.split(chunk_size) if prompts is not None else [None] * len(token_chunks)

        out_chunks = []
        for tok_c, prompt_c in zip(token_chunks, prompt_chunks):
            if torch.is_grad_enabled() and self.use_checkpoint:
                out_c = checkpoint(self._trunk_chunk, tok_c, prompt_c, use_reentrant=False)
            else:
                out_c = self._trunk_chunk(tok_c, prompt_c)
            out_chunks.append(out_c)

        cls_out = torch.cat(out_chunks, dim=0)  # (N, D)
        return cls_out.view(B, S, M, D)
