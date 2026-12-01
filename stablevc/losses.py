"""Duration loss (MSE on log-duration) and the overall training objective
combination L = L_CFM + L_dur + lambda * L_GRL (Eq. 7)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def duration_loss(pred_log_dur: torch.Tensor, gt_durations: torch.Tensor,
                   mask: torch.Tensor | None = None) -> torch.Tensor:
    gt_log_dur = torch.log(gt_durations.clamp(min=1).to(pred_log_dur.dtype))
    loss = F.mse_loss(pred_log_dur, gt_log_dur, reduction="none")
    if mask is not None:
        mask_f = mask.to(loss.dtype)
        loss = (loss * mask_f).sum() / mask_f.sum().clamp(min=1.0)
    else:
        loss = loss.mean()
    return loss


def grl_loss(logits: torch.Tensor, speaker_ids: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, speaker_ids)


def total_loss(l_cfm: torch.Tensor, l_dur: torch.Tensor, l_grl: torch.Tensor,
                grl_lambda: float = 0.1) -> torch.Tensor:
    return l_cfm + l_dur + grl_lambda * l_grl
