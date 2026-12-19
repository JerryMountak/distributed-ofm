import torch
import torch.nn.functional as F
from torch import nn


class UnifiedTaskHead(nn.Module):
    """
    One head, three tasks, shared per-service embeddings (mean over metrics).

    Branches:
      rca        — per-service scorer (LayerNorm -> MLP -> scalar), masked -inf.
      system     — masked attention-pool ⊕ masked mean -> classification MLP.
      detection  — single binary logit from the pooled system embedding.
                   `derived_detection_logit` is the classifier's
                   log p(¬normal) − log p(normal), for comparison.

    Input:  x (B, S, M, D); service_mask (B, S) bool (True = active)
    Output: dict with
      system_logits      (B, n_classes)
      detection_logit    (B,)
      derived_detection_logit (B,)  — no extra parameters, from system_logits
      service_logits     (B, S)     — -inf on inactive services
      confidences, ranked_services, ranked_confidences
    """

    def __init__(self, dim: int, n_classes: int, normal_idx: int = 0, hidden_dim: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.normal_idx = normal_idx
        h = hidden_dim or dim

        def _mlp(in_dim: int, out_dim: int, final_bias: bool = True):
            return nn.Sequential(
                nn.Linear(in_dim, h),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(h, out_dim, bias=final_bias),
            )

        self.rca_norm = nn.LayerNorm(dim)
        # No bias: a shared bias is softmax-invariant over S.
        self.rca_scorer = _mlp(dim, 1, final_bias=False)

        self.pool_score = nn.Linear(dim, 1)
        self.system_mlp = _mlp(2 * dim, n_classes)
        self.detection_mlp = _mlp(2 * dim, 1)

    def forward(
        self, x: torch.Tensor, service_mask: torch.Tensor | None = None, rca_x: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """rca_x: optional (B, S, M', D) input for the RCA branch only; used by the
        task-decoupled fusion arms."""
        if x.dim() != 4:
            raise ValueError(f"UnifiedTaskHead expects (B, S, M, D), got {tuple(x.shape)}")
        B, S, _M, _D = x.shape
        if service_mask is None:
            service_mask = torch.ones(B, S, dtype=torch.bool, device=x.device)

        service_emb = x.mean(dim=2)  # (B, S, D)
        rca_emb = rca_x.mean(dim=2) if rca_x is not None else service_emb

        rca_logits = self.rca_scorer(self.rca_norm(rca_emb)).squeeze(-1)  # (B, S)
        rca_logits = rca_logits.masked_fill(~service_mask.bool(), float("-inf"))
        confidences = torch.softmax(rca_logits, dim=-1)
        ranked_services = torch.argsort(confidences, dim=-1, descending=True)
        ranked_confidences = torch.gather(confidences, dim=1, index=ranked_services)

        mask_f = service_mask.to(x.dtype).unsqueeze(-1)
        count = mask_f.sum(dim=1).clamp(min=1e-6)
        mean_emb = (service_emb * mask_f).sum(dim=1) / count

        scores = self.pool_score(service_emb).squeeze(-1)
        # -1e4 not -inf: safe under fp16/bf16 and all-masked rows
        scores = scores.masked_fill(~service_mask, -1e4)
        attn = torch.softmax(scores.float(), dim=1).to(x.dtype)
        attn_emb = torch.einsum("bs,bsd->bd", attn, service_emb)

        system_emb = torch.cat([attn_emb, mean_emb], dim=-1)  # (B, 2D)
        system_logits = self.system_mlp(system_emb)  # (B, C)
        detection_logit = self.detection_mlp(system_emb).squeeze(-1)  # (B,)

        logp = F.log_softmax(system_logits.float(), dim=-1)
        p_norm = logp[:, self.normal_idx]
        p_anom = torch.logsumexp(logp[:, [c for c in range(logp.shape[1]) if c != self.normal_idx]], dim=-1)
        derived_detection_logit = (p_anom - p_norm).to(system_logits.dtype)

        return {
            "system_logits": system_logits,
            "detection_logit": detection_logit,
            "derived_detection_logit": derived_detection_logit,
            "service_logits": rca_logits,
            "confidences": confidences,
            "ranked_services": ranked_services,
            "ranked_confidences": ranked_confidences,
        }


class MultiTaskLoss:
    """
    L = λ_cls·CE(system_logits, anomaly_type, class_weight)
      + λ_rca·CE(service_logits[rc>=0], root_cause[rc>=0])
      + λ_det·BCE(detection_logit, anomaly_type != normal_idx)

    Defaults: λ_cls=1.0, λ_rca=1.0, λ_det=0.3 (detection gets a small weight so
    the easiest gradient cannot dominate). The RCA term contributes 0 for
    batches with no anomalous rows. Returns (total, parts_dict).
    """

    def __init__(
        self,
        lambda_cls: float = 1.0,
        lambda_rca: float = 1.0,
        lambda_det: float = 0.3,
        normal_idx: int = 0,
        class_weight: torch.Tensor | None = None,
    ):
        self.l_cls, self.l_rca, self.l_det = lambda_cls, lambda_rca, lambda_det
        self.normal_idx = normal_idx
        self.class_weight = class_weight

    def __call__(
        self, outputs: dict[str, torch.Tensor], anomaly_type: torch.Tensor, root_cause: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        L_cls = F.cross_entropy(outputs["system_logits"], anomaly_type, weight=self.class_weight)

        rc_rows = root_cause >= 0
        if rc_rows.any():
            L_rca = F.cross_entropy(outputs["service_logits"][rc_rows], root_cause[rc_rows].long())
        else:
            # Not `service_logits.sum() * 0`: masked entries are -inf and -inf * 0 = NaN.
            L_rca = outputs["service_logits"].new_zeros(())

        y_bin = (anomaly_type != self.normal_idx).to(outputs["detection_logit"].dtype)
        L_det = F.binary_cross_entropy_with_logits(outputs["detection_logit"], y_bin)

        total = self.l_cls * L_cls + self.l_rca * L_rca + self.l_det * L_det
        parts = {"loss_cls": float(L_cls.detach()), "loss_rca": float(L_rca.detach()), "loss_det": float(L_det.detach())}
        return total, parts
