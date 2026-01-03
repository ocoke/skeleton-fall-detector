import os, json, math, random
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class PoseGRUAttnClassifier(nn.Module):
    """
    Frame encoder: flatten (K*F) -> MLP -> 128
    Temporal encoder: GRU(128 -> H)
    Mask-aware attention pooling over time -> logits
    """
    def __init__(self, k: int, f: int, hid: int = 128, mlp: int = 128, dropout: float = 0.10):
        super().__init__()
        self.kf = k * f
        self.mlp = nn.Sequential(
            nn.Linear(self.kf, mlp),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(mlp, 128),
            nn.ReLU(inplace=True),
        )
        self.gru = nn.GRU(input_size=128, hidden_size=hid, num_layers=1, batch_first=True)
        self.att = nn.Sequential(
            nn.Linear(hid, hid // 2),
            nn.Tanh(),
            nn.Linear(hid // 2, 1)
        )
        self.head = nn.Linear(hid, 1)

    def forward(self, X: torch.Tensor, mask_t: Optional[torch.Tensor] = None):
        """
        X: (B, T, K, F)
        mask_t: (B, T) with 0/1 (optional)
        """
        B, T, K_, F_ = X.shape
        x = X.view(B, T, K_ * F_)
        x = self.mlp(x)            # (B,T,128)
        h, _ = self.gru(x)         # (B,T,H)

        if mask_t is not None:
          m = mask_t.to(h.device).float()          # (B,T) in [0..1]
          a = self.att(h).squeeze(-1)              # (B,T)

          a = a.masked_fill(m <= 0, -1e9)
          a = a + torch.log(torch.clamp(m, min=1e-6))  # quality bias

          w = torch.softmax(a, dim=1)

          all_zero = (m.sum(dim=1, keepdim=True) <= 0)
          if all_zero.any():
              w_fallback = torch.softmax(self.att(h).squeeze(-1), dim=1)
              w = torch.where(all_zero, w_fallback, w)

          pooled = torch.sum(h * w.unsqueeze(-1), dim=1)
        else:
            pooled = h.mean(dim=1)


        logit = self.head(pooled).squeeze(-1)  # (B,)
        return logit
