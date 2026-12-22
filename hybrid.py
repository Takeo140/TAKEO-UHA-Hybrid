"""TAKEO x UHA/ACM-TY hybrid physical AI.

Horizon-decay weighted ensemble of TAKEO Symplectic AI, UHA-PhysAI
(UltraCore HyperAlgebra) and ACM-TY (rollout-corrected snapshot ensemble).
No retraining: existing weights are blended at prediction time.

Initial weights [Symplectic 0.02, UHA 0.49, ACM-TY 0.49]; during rollout
the kernel (UHA/ACM) weights are multiplied by 0.05**step and
renormalised, so step 0 is kernel-dominated (accurate 1-step) and later
steps are Symplectic-dominated (stable rollout).
9 members, 614,090 parameters. CPU/GPU auto-switch, FP32, Apache-2.0.
"""
import os
import numpy as np
import torch

from symplectic_model import NewTypePhysicalAI
from uha_model import UHAPhysAI
from acm_model import ACMTY

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW = 16
WEIGHTS = (0.02, 0.49, 0.49)  # symplectic, uha, acm
DECAY = 0.05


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


class HybridPhysicalAI:
    """Predict the next 4-d physical state from a window of 16 states."""

    def __init__(self, device="auto"):
        self.device = resolve_device(device)
        self.families = [
            _ensemble(NewTypePhysicalAI, "symplectic_weights.pt", self.device),
            _ensemble(UHAPhysAI, "uha_weights.pt", self.device),
            _ensemble(ACMTY, "acm_weights.pt", self.device, key="snapshot_state_dicts"),
        ]
        self.params = sum(
            sum(p.numel() for p in m.parameters())
            for fam in self.families for m in fam
        )

    def _family_predict(self, members, x):
        with torch.no_grad():
            return torch.stack([m(x) for m in members]).mean(0)

    def predict(self, window, step=0):
        """window: (batch, 16, 4) array/tensor. step: rollout step index."""
        x = torch.as_tensor(window, dtype=torch.float32, device=self.device)
        w = np.array(WEIGHTS, dtype=float)
        if step > 0:
            w[1:] *= DECAY ** step
            w = w / w.sum()
        out = None
        for wi, members in zip(w, self.families):
            if wi < 1e-9:
                continue
            p = self._family_predict(members, x)
            out = wi * p if out is None else out + wi * p
        return out

    def rollout(self, window, horizon=10):
        """window: (batch, 16, 4). Returns (batch, horizon, 4) tensor."""
        seq = torch.as_tensor(window, dtype=torch.float32, device=self.device)
        preds = []
        for h in range(horizon):
            p = self.predict(seq, step=h)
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
