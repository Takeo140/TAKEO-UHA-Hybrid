"""TAKEO New-Type AI -- seed 1: Symplectic Quantum-Complex Physical AI.

A new seed building on TAKEO Unified Physical AI's three forms
(discrete complex algebra, quantum-discrete data re-uploading, physical
Transformer attention), with three new elements:

1. Derivative-jet encoding: the state window is encoded together with
   its first, second and third finite differences (a discrete jet),
   packed as complex channels, so local dynamics order is explicit.
2. Symplectic latent integrator: the pooled latent state is split into
   position/momentum halves and advanced by alternating learned
   leapfrog (kick-drift-kick) updates, a structure prior borrowed from
   Hamiltonian mechanics. This is a prior, not a proof of conservation.
3. Cubic-extrapolation residual readout: the model corrects a cubic
   (4-point) extrapolation instead of a quadratic one, and is trained
   with a multi-step rollout-consistency loss (see train.py).

Quantum-discrete layers are ordinary complex linear algebra on classical
hardware (learned phase rotations + entangling pair mixing); no quantum
hardware is used or needed. Complex tensors are stored as real pairs
(..., 2, D) = (real, imag) and complex-linear maps use the exact block
form [[Wr,-Wi],[Wi,Wr]] on real BLAS. FP32 throughout.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


class ComplexLinear(nn.Module):
    def __init__(self, din, dout, bias=True, scale=1.0):
        super().__init__()
        s = (din ** -0.5) * scale
        self.wr = nn.Parameter(torch.randn(dout, din) * s)
        self.wi = nn.Parameter(torch.randn(dout, din) * s)
        self.b = nn.Parameter(torch.zeros(2, dout)) if bias else None

    def forward(self, z):                      # z: (..., 2, din)
        r, i = z[..., 0, :], z[..., 1, :]
        out = torch.stack((F.linear(r, self.wr) - F.linear(i, self.wi),
                           F.linear(r, self.wi) + F.linear(i, self.wr)), dim=-2)
        return out + self.b if self.b is not None else out


def cnorm(z):
    rms = z.pow(2).sum(-2).mean(-1, keepdim=True).add(1e-6).sqrt().unsqueeze(-2)
    return z / rms


class QuantumDiscreteLayer(nn.Module):
    """Data re-uploading: learned phase rotations + entangling mixing."""
    def __init__(self, d):
        super().__init__()
        self.theta = nn.Parameter(torch.randn(d) * 0.1)
        self.phi = nn.Parameter(torch.randn(d) * 0.1)
        self.mix = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _rotate(z, ang):
        c, s = torch.cos(ang), torch.sin(ang)
        r, i = z[..., 0, :], z[..., 1, :]
        return torch.stack((r * c - i * s, r * s + i * c), dim=-2)

    def forward(self, z, upload):
        z = self._rotate(z + upload, self.theta)
        partner = torch.roll(z, shifts=z.shape[-1] // 2, dims=-1)
        a = (z + partner) / math.sqrt(2)
        b = (z - partner) / math.sqrt(2)
        half = z.shape[-1] // 2
        entangled = torch.cat((a[..., :half], b[..., half:]), dim=-1)
        m = torch.sigmoid(self.mix)
        z = (1 - m) * z + m * entangled
        return cnorm(self._rotate(z, self.phi))


class ComplexAttention(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.heads, self.hd = heads, d // heads
        self.q = ComplexLinear(d, d, bias=False)
        self.k = ComplexLinear(d, d, bias=False)
        self.v = ComplexLinear(d, d, bias=False)
        self.o = ComplexLinear(d, d, bias=False)

    def forward(self, z):                      # (B,T,2,D)
        B, T, _, D = z.shape
        def split(t):
            return t.view(B, T, 2, self.heads, self.hd).permute(0, 3, 1, 2, 4)
        q, k, v = split(self.q(z)), split(self.k(z)), split(self.v(z))
        scores = torch.einsum('bhtcd,bhscd->bhts', q, k) / math.sqrt(self.hd)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=z.device), 1)
        probs = F.softmax(scores.masked_fill(mask, float('-inf')), dim=-1)
        y = torch.einsum('bhts,bhscd->bhtcd', probs, v)
        y = y.permute(0, 2, 3, 1, 4).reshape(B, T, 2, D)
        return self.o(y), probs


class PhysicalBlock(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.attn = ComplexAttention(d, heads)
        self.fc = ComplexLinear(d, 2 * d)
        self.proj = ComplexLinear(2 * d, d)

    def forward(self, z):
        a, probs = self.attn(cnorm(z))
        z = z + a
        z = z + self.proj(F.gelu(self.fc(cnorm(z))))
        return z, probs


class SymplecticIntegrator(nn.Module):
    """Learned leapfrog steps on a split latent (q, p), each (B,2,D/2).

    Kick-drift-kick with small learned step sizes; the force/velocity
    maps are complex-linear + GELU. Structure prior only.
    """
    def __init__(self, d, steps=4):
        super().__init__()
        assert d % 2 == 0
        h = d // 2
        self.steps = steps
        self.force = nn.ModuleList(ComplexLinear(h, h) for _ in range(steps))
        self.vel = nn.ModuleList(ComplexLinear(h, h) for _ in range(steps))
        self.log_dt = nn.Parameter(torch.full((steps,), -4.0))

    def forward(self, z):                      # (B,2,D)
        h = z.shape[-1] // 2
        q, p = z[..., :h], z[..., h:]
        for s in range(self.steps):
            dt = torch.exp(self.log_dt[s]) * 0.1
            p = p + dt * F.gelu(self.force[s](cnorm(q)))
            q = q + dt * F.gelu(self.vel[s](cnorm(p)))
            p = p + dt * F.gelu(self.force[s](cnorm(q)))
        return torch.cat((q, p), dim=-1)


def pack_state(x):
    """4 real coords -> 2 complex: (x0 + i x1, x2 + i x3) as (...,2,2)."""
    return torch.stack((torch.stack((x[..., 0], x[..., 2]), -1),
                        torch.stack((x[..., 1], x[..., 3]), -1)), dim=-2)


class NewTypePhysicalAI(nn.Module):
    def __init__(self, d=48, layers=2, qlayers=2, heads=4, symplectic_steps=4):
        super().__init__()
        self.d = d
        # jet channels: state, d1, d2, d3 -> 4 x 2 complex = 8
        self.embed = ComplexLinear(8, d)
        self.pos = nn.Parameter(torch.randn(64, 2, d) * 0.02)
        self.qlayers = nn.ModuleList(QuantumDiscreteLayer(d) for _ in range(qlayers))
        self.blocks = nn.ModuleList(PhysicalBlock(d, heads) for _ in range(layers))
        self.integrator = SymplecticIntegrator(d, symplectic_steps)
        self.wh = ComplexLinear(d, d, bias=False)   # gated complex scan (Unified)
        self.wgx = nn.Linear(2 * d, d)
        self.readout = ComplexLinear(d, 2, scale=0.1)
        self.blend = nn.Parameter(torch.tensor(0.0))
        self.cubic_coef = nn.Parameter(torch.tensor(0.0))
        self.symplectic_scale = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def jet(seq):
        z0 = pack_state(seq)
        def diff(z, scale):
            dz = torch.zeros_like(z)
            dz[:, 1:] = (z[:, 1:] - z[:, :-1]) * scale
            return dz
        d1 = diff(z0, 10.0)
        d2 = diff(diff(z0, 1.0), 10.0)   # 2nd difference x10
        d3 = diff(diff(diff(z0, 1.0), 1.0), 10.0)  # 3rd difference x10
        return torch.cat((z0, d1, d2, d3), dim=-1)          # (B,T,2,8)

    def forward(self, seq, return_reg=False):
        seq = seq.float()  # FP32 baseline on both CPU and CUDA
        upload = self.embed(self.jet(seq))
        z = upload + self.pos[:seq.shape[1]]
        for q in self.qlayers:
            z = q(z, upload * 0.5)
        energies, entropies = [], []
        for blk in self.blocks:
            z, probs = blk(z)
            energies.append(z.pow(2).sum(-2).mean())
            entropies.append(-(probs.clamp_min(1e-9).log() * probs).sum(-1).mean())
        # gated complex recurrent scan (from TAKEO Unified), then
        # symplectic latent integrator (new, near-identity at init)
        h = torch.zeros(seq.shape[0], 2, self.d, device=seq.device)
        for t in range(z.shape[1]):
            cand = torch.tanh(z[:, t] + self.wh(h))
            gate_in = torch.cat((z[:, t, 0], h[:, 0]), dim=-1)
            gate = torch.sigmoid(self.wgx(gate_in)).unsqueeze(1)
            h = (1 - gate) * h + gate * cand
        h = h + torch.tanh(self.symplectic_scale) * self.integrator(cnorm(h))
        out = self.readout(cnorm(h))                        # (B,2,2)
        delta = torch.stack((out[:, 0, 0], out[:, 1, 0],
                             out[:, 0, 1], out[:, 1, 1]), dim=-1)
        x0, x1, x2, x3 = seq[:, -1], seq[:, -2], seq[:, -3], seq[:, -4]
        d1, d2 = x0 - x1, x1 - x2
        cubic = 4 * x0 - 6 * x1 + 4 * x2 - x3
        quad = 3 * x0 - 3 * x1 + x2
        base = (x0 + d1 + torch.sigmoid(self.blend) * (d1 - d2)
                + torch.tanh(self.cubic_coef) * (cubic - quad))
        pred = base + 0.1 * delta
        if return_reg:
            reg = torch.stack(energies).var() + 0.1 * torch.stack(entropies).var()
            return pred, reg
        return pred


class Ensemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, seq):
        return torch.stack([m(seq) for m in self.members]).mean(0)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def resolve_device(name="auto"):
    """'auto' = single NVIDIA CUDA GPU if available, else CPU.

    Requesting CUDA when unavailable raises instead of silently falling
    back, so results are never mislabeled.
    """
    if name is None or str(name) == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(str(name))
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but no NVIDIA GPU / CUDA build of PyTorch "
                "is available on this machine")
        if device.index is None:
            device = torch.device("cuda:0")
    elif device.type != "cpu":
        raise ValueError(f"unsupported device: {name!r} (use auto/cpu/cuda)")
    return device


def ensure_fp32(model):
    return model.float()


def warm_start_from_unified(model, unified_state):
    """Initialize from TAKEO Unified Physical AI weights (Takeo140 repo).

    Shared shapes (pos, qlayers, blocks, scan, readout, blend) are copied;
    the embed's first 4 jet channels copy Unified's embed and the new
    derivative-jet channels start at zero, so the model initially matches
    Unified closely before fine-tuning. Returns copied key count.
    """
    own = model.state_dict()
    copied = 0
    with torch.no_grad():
        for k, v in unified_state.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v); copied += 1
        for name in ('embed.wr', 'embed.wi'):
            if name in unified_state:
                own[name].zero_()
                own[name][:, :4].copy_(unified_state[name]); copied += 1
    model.load_state_dict(own)
    return copied
