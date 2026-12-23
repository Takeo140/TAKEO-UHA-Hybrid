"""Noise-robust direct model for the sensor package (Apache-2.0).

The v2 cubic corrector is near-exact on clean synthetic windows and
fragile under sensor corruption. When the estimated noise level is
non-trivial, prediction switches to this direct model: an MLP over the
raw window + observation mask + noise estimate, trained with per-batch
corruption augmentation (noise / missing / dropouts / spikes / small
calibration jitter) to predict the clean next state. Clean input keeps
the exact v2 path; the two are blended by estimated noise level.
"""
import os

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))


class DirectRobustModel(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16 * 4 * 2 + 4, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 4))

    def forward(self, x, mask, sigma):
        """x (N,16,4) NaN-filled 0, mask (N,16,4), sigma (N,4)."""
        f = torch.cat([x.reshape(len(x), -1), mask.reshape(len(x), -1),
                       sigma], 1)
        return x[:, -1] + torch.tanh(self.net(f))

    @classmethod
    def load(cls, path=None):
        m = cls()
        m.load_state_dict(torch.load(
            path or os.path.join(HERE, "robust_weights.pt"),
            map_location="cpu", weights_only=True))
        m.eval()
        return m


def predict_robust(model, head, raw_windows, cleaned, sigma):
    """raw_windows: calibrated corrupted windows (N,16,4, NaN allowed);
    cleaned/sigma from clean_windows_batch. Returns (N,4) numpy."""
    outs = []
    for i in range(0, len(cleaned), 512):
        w = cleaned[i:i + 512].astype(np.float32)
        raw = np.asarray(raw_windows[i:i + 512], float)
        sig = sigma[i:i + 512]
        mask = np.isfinite(raw).astype(np.float32)
        with torch.no_grad():
            direct = head(torch.tensor(np.nan_to_num(raw).astype(np.float32)),
                          torch.tensor(mask),
                          torch.tensor(np.repeat(
                              np.median(sig, 1, keepdims=True), 4, 1)
                              .astype(np.float32)))
            exact = model.predict(w)
        a = np.clip((np.median(sig, 1) - 0.002) / 0.01, 0, 1)
        a_t = torch.tensor(a, dtype=torch.float32).unsqueeze(1)
        outs.append(((1 - a_t) * exact + a_t * direct).cpu().numpy())
    return np.concatenate(outs)
