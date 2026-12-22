"""TAKEO Unified Physical AI.

One small open-weight model combining the three forms in Takeo Yamamoto's
earlier seeds:

1. Discrete complex-valued algebra (TAKEO Discrete Physical AI):
   four real state coordinates are packed into two complex values and
   processed by complex-linear maps and a gated complex recurrent scan.
2. Quantum-discrete circuit form (quantum_discrete / quantum_trained):
   data re-uploading layers of learned phase rotations (Rz-like) and
   fixed entangling pair-mixing (CNOT/Hadamard-like permutations),
   executed as ordinary complex linear algebra on classical hardware.
   This is not a quantum computer and needs no quantum hardware.
3. Physical Transformer: causal multi-head attention over the state
   window (attention = interaction, residual stream = conserved path),
   with layer-energy and attention-entropy regularizers.

Complex tensors are stored as real pairs (..., 2, D) = (real, imag);
complex-linear maps use the exact block form [[Wr,-Wi],[Wi,Wr]], which
is mathematically identical to complex multiplication but runs on fast
real BLAS. The readout predicts a correction to quadratic extrapolation,
so training starts near a strong physics baseline.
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
        out_r = F.linear(r, self.wr) - F.linear(i, self.wi)
        out_i = F.linear(r, self.wi) + F.linear(i, self.wr)
        out = torch.stack((out_r, out_i), dim=-2)
        return out + self.b if self.b is not None else out


def cnorm(z):
    rms = z.pow(2).sum(-2).mean(-1, keepdim=True).add(1e-6).sqrt().unsqueeze(-2)
    return z / rms


class QuantumDiscreteLayer(nn.Module):
    """Re-uploading layer: learned phase rotations + entangling mixing."""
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
        def split(t):                          # -> (B,H,T,2,hd)
            return t.view(B, T, 2, self.heads, self.hd).permute(0, 3, 1, 2, 4)
        q, k, v = split(self.q(z)), split(self.k(z)), split(self.v(z))
        # Re(q . conj(k)) = qr*kr + qi*ki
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


class UnifiedPhysicalAI(nn.Module):
    def __init__(self, d=64, layers=3, qlayers=3, heads=4):
        super().__init__()
        self.d = d
        self.embed = ComplexLinear(4, d)
        self.pos = nn.Parameter(torch.randn(64, 2, d) * 0.02)
        self.qlayers = nn.ModuleList(QuantumDiscreteLayer(d) for _ in range(qlayers))
        self.blocks = nn.ModuleList(PhysicalBlock(d, heads) for _ in range(layers))
        self.wh = ComplexLinear(d, d, bias=False)
        self.wgx = nn.Linear(2 * d, d)
        self.readout = ComplexLinear(d, 2, scale=0.1)
        self.blend = nn.Parameter(torch.tensor(0.0))

    def forward(self, seq, return_reg=False):
        seq = seq.float()  # FP32 baseline on both CPU and CUDA
        # pack state into 2 complex, plus scaled differences -> 4 complex
        def pack(x):
            return torch.stack((torch.stack((x[..., 0], x[..., 2]), -1),
                                torch.stack((x[..., 1], x[..., 3]), -1)), dim=-2)
        z0 = pack(seq)
        dz = torch.zeros_like(z0)
        dz[:, 1:] = (z0[:, 1:] - z0[:, :-1]) * 10.0
        inp = torch.cat((z0, dz), dim=-1)                    # (B,T,2,4)
        upload = self.embed(inp)
        z = upload + self.pos[: seq.shape[1]]
        for q in self.qlayers:
            z = q(z, upload * 0.5)
        energies, entropies = [], []
        for blk in self.blocks:
            z, probs = blk(z)
            energies.append(z.pow(2).sum(-2).mean())
            entropies.append(-(probs.clamp_min(1e-9).log() * probs).sum(-1).mean())
        h = torch.zeros(seq.shape[0], 2, self.d, device=seq.device)
        for t in range(z.shape[1]):
            cand = torch.tanh(z[:, t] + self.wh(h))
            gate_in = torch.cat((z[:, t, 0], h[:, 0]), dim=-1)
            gate = torch.sigmoid(self.wgx(gate_in)).unsqueeze(1)
            h = (1 - gate) * h + gate * cand
        out = self.readout(cnorm(h))                         # (B,2,2)
        delta = torch.stack((out[:, 0, 0], out[:, 1, 0],
                             out[:, 0, 1], out[:, 1, 1]), dim=-1)
        d1 = seq[:, -1] - seq[:, -2]
        d2 = seq[:, -2] - seq[:, -3]
        base = seq[:, -1] + d1 + torch.sigmoid(self.blend) * (d1 - d2)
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
    """Resolve 'auto'/'cpu'/'cuda'/'cuda:N' to a torch.device.

    'auto' picks a single NVIDIA CUDA GPU when available, else CPU.
    Requesting CUDA when it is unavailable raises instead of silently
    falling back, so benchmark results are never mislabeled.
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
    """Keep the FP32 baseline: cast all parameters/buffers to float32."""
    return model.float()
