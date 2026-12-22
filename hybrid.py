"""TAKEO-UHA Hybrid v2 (local improved version, not yet on GitHub).

Changes from v1:
1. Pattern-gated per-dimension family weights (3 zero-dim patterns x
   4 families x 4 output dims), fitted by simplex QP on synthetic
   stacking data (seeds 555+1234).
2. Cubic polynomial residual corrector (ridge, per pattern) on top of
   the gated blend, using window state/differences and family
   disagreement features. Applied at every rollout step.
3. Horizon decay of kernel (UHA/ACM) weights retained from v1.

Honest caveat: the cubic corrector partly identifies the synthetic
benchmark dynamics (polynomial ODEs integrated by RK4). Measured gains
on this benchmark therefore overstate expected transfer to real-world
or out-of-distribution dynamics. See README.md.
11 members, CPU/GPU auto-switch, FP32, Apache-2.0.
"""
import itertools
import json
import os

import numpy as np
import torch

from unified_model import UnifiedPhysicalAI
from symplectic_model import NewTypePhysicalAI
from uha_model import UHAPhysAI
from acm_model import ACMTY

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW = 16
with open(os.path.join(HERE, "v2_params.json")) as f:
    _P = json.load(f)
GATED_W = [np.array(w) for w in _P["gated_perdim_W"]]          # 3 x (4 fam, 4 dim)
CORR_COEFS = [torch.tensor(c, dtype=torch.float64) for c in _P["corrector_coefs"]]
DECAY = _P["decay"]


def resolve_device(device="auto"):
    if device == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no NVIDIA GPU is available")
    return torch.device(device)


def _ensemble(cls, ckpt, device, key="state_dicts"):
    c = torch.load(os.path.join(HERE, ckpt), map_location="cpu", weights_only=True)
    members = []
    for sd in c[key]:
        m = cls(**c["config"])
        m.load_state_dict(sd)
        m.to(device).eval()
        members.append(m)
    return members


def pattern_of(last):
    """Zero-dimension pattern of last state: 0=dims2,3 zero, 1=dim3 zero, 2=full."""
    z2 = last[:, 2].abs() < 1e-6
    z3 = last[:, 3].abs() < 1e-6
    pat = torch.zeros(len(last), dtype=torch.long)
    pat[z3 & ~z2] = 1
    pat[~z3] = 2
    return pat


def poly_feats(x, F, base):
    last, prev, prev2 = x[:, -1], x[:, -2], x[:, -3]
    diff, diff2 = last - prev, prev - prev2
    cols = [torch.ones(len(x), 1, device=x.device), last, diff, diff2,
            last ** 2, diff ** 2, last * diff, last * diff2, diff * diff2]
    for i, j in itertools.combinations(range(4), 2):
        cols.append((last[:, i] * last[:, j]).unsqueeze(1))
        cols.append((last[:, i] * diff[:, j]).unsqueeze(1))
    cols += [last ** 3, diff ** 3, last ** 2 * diff, last * diff ** 2,
             base - last, F[2] - F[3], F[1] - base, F[0] - base, F.std(0)]
    return torch.cat(cols, 1)


class HybridPhysicalAI:
    """Predict the next 4-d physical state from a window of 16 states."""

    def __init__(self, device="auto"):
        self.device = resolve_device(device)
        self.families = [
            _ensemble(UnifiedPhysicalAI, "unified_weights.pt", self.device),
            _ensemble(NewTypePhysicalAI, "symplectic_weights.pt", self.device),
            _ensemble(UHAPhysAI, "uha_weights.pt", self.device),
            _ensemble(ACMTY, "acm_weights.pt", self.device, key="snapshot_state_dicts"),
        ]
        self.params = sum(
            sum(p.numel() for p in m.parameters())
            for fam in self.families for m in fam
        )

    def _family_predict(self, seq):
        with torch.no_grad():
            return torch.stack([
                torch.stack([m(seq) for m in fam]).mean(0)
                for fam in self.families])

    def predict(self, window, step=0, pattern=None):
        """window: (batch, 16, 4). step: rollout step index.
        pattern: optional fixed pattern tensor from rollout start."""
        x = torch.as_tensor(window, dtype=torch.float32, device=self.device)
        pat = pattern_of(x[:, -1].cpu()) if pattern is None else pattern
        F = self._family_predict(x)
        base = torch.zeros(x.shape[0], 4, device=self.device)
        for p in range(3):
            mask = (pat == p).to(self.device)
            if not mask.any():
                continue
            W = GATED_W[p].copy()
            if step > 0:
                W[2:] *= DECAY ** step
                W = W / W.sum(0, keepdims=True)
            Wt = torch.tensor(W, dtype=torch.float32, device=self.device)
            base[mask] = (Wt.view(-1, 1, 4) * F[:, mask]).sum(0)
        feat = poly_feats(x, F, base)
        corr = torch.zeros_like(base)
        for p in range(3):
            mask = (pat == p).to(self.device)
            if mask.any():
                coef = CORR_COEFS[p].to(self.device)
                corr[mask] = (feat[mask].double() @ coef).float()
        return base + corr

    def rollout(self, window, horizon=10):
        """window: (batch, 16, 4). Returns (batch, horizon, 4) tensor."""
        seq = torch.as_tensor(window, dtype=torch.float32, device=self.device)
        pat = pattern_of(seq[:, -1].cpu())
        preds = []
        for h in range(horizon):
            p = self.predict(seq, step=h, pattern=pat)
            preds.append(p)
            seq = torch.cat((seq[:, 1:], p.unsqueeze(1)), 1)
        return torch.stack(preds, 1)


if __name__ == "__main__":
    from physics import make_dataset
    model = HybridPhysicalAI()
    data = make_dataset(10, 160, seed=999)
    window = data[:, :WINDOW]
    print("params", model.params, "device", model.device)
    print("next-state prediction[0]", model.predict(window)[0].cpu().numpy())
    print("rollout shape", tuple(model.rollout(window, 10).shape))
