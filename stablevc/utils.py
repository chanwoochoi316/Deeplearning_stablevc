from __future__ import annotations

import torch


def length_to_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """(B,) lengths -> (B, max_len) bool mask, True = valid position."""
    if max_len is None:
        max_len = int(lengths.max().item())
    ar = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return ar < lengths.unsqueeze(1)
