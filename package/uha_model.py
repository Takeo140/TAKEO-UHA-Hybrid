"""UHA-PhysAI: trainable AI built on UltraCore HyperAlgebra (UHA).

Mapping from the Lean blueprint (UHA.lean) to a trainable model:
  - State n            -> real vector h in R^n (float analogue of Fin n -> U64;
                          modular U64 arithmetic is not differentiable, so the
                          algebra is kept and the word type is relaxed to R)
  - Coeff / mul        -> bilinear hyperalgebra product
                          (x*y)_i = sum_{j,k} x_j y_k C[j,k,i], C learned
  - F(x) = mul C x x   -> quadratic map, plus linear+constant terms obtained
                          by augmenting the state with a constant 1 channel
                          (i.e. C extended by one index fixed to 1)
  - step / tick        -> h <- h + a * (F(h) - h), a = sigmoid(active),
                          the Lean `step C x (active halt)` with a learned
                          per-channel active mask; RMS-normalised for stability
  - run k              -> k ticks of the above (machineStep iteration)
  - registers/memory/ISA -> not needed for inference; the input window is
                          projected into the UHA state (input layer) and a
                          linear readout predicts a correction to cubic
                          extrapolation (output layer)

Safety layer mirrors PhysAI_Safety.lean exactly (integer arithmetic):
  sat / decode / select / shielded, with the proved bound
  |applied force| <= F for any raw policy output.
"""
import torch
import torch.nn as nn


class HyperAlgebra(nn.Module):
    """Bilinear product with learned structure constants C[j,k,i]."""

    def __init__(self, n):
        super().__init__()
        self.n = n
        # Var(F_i) ~ n^2 * sigma_C^2 for unit-variance h -> sigma_C = 1/n
        self.C = nn.Parameter(torch.randn(n, n, n) / n)
        self.lin = nn.Parameter(torch.randn(n, n) * (1.0 / n ** 0.5) * 0.5)
        self.bias = nn.Parameter(torch.zeros(n))
        self.active_logit = nn.Parameter(torch.zeros(n))  # a = 0.5 at init

    def F(self, h):
        # (h*h)_i = sum_{j,k} h_j h_k C[j,k,i]
        quad = torch.einsum('bj,bk,jki->bi', h, h, self.C)
        return quad + h @ self.lin.T + self.bias

    def tick(self, h):
        # Lean: step C x a = x + a * (F x - x); RMS-norm keeps F bounded.
        hn = h / torch.sqrt(torch.mean(h * h, dim=-1, keepdim=True) + 1e-6)
        a = torch.sigmoid(self.active_logit)
        return h + a * (self.F(hn) - h)


class UHAPhysAI(nn.Module):
    def __init__(self, n=48, ticks=8, window=16):
        super().__init__()
        self.n, self.ticks, self.window = n, ticks, window
        # Input layer: window states + scaled finite differences (jet)
        in_dim = window * 4 + 12
        self.in_proj = nn.Linear(in_dim, n)
        self.uha = HyperAlgebra(n)
        self.out = nn.Linear(n, 4)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def features(self, x):
        # x: (B, window, 4)
        d1 = (x[:, -1] - x[:, -2]) * 10.0
        d2 = ((x[:, -1] - x[:, -2]) - (x[:, -2] - x[:, -3])) * 10.0
        d3 = (((x[:, -1] - x[:, -2]) - (x[:, -2] - x[:, -3]))
              - ((x[:, -2] - x[:, -3]) - (x[:, -3] - x[:, -4]))) * 10.0
        return torch.cat([x.reshape(x.shape[0], -1), d1, d2, d3], dim=-1)

    def forward(self, x):
        h = torch.tanh(self.in_proj(self.features(x)))
        for _ in range(self.ticks):
            h = self.uha.tick(h)
        cubic = 4 * x[:, -1] - 6 * x[:, -2] + 4 * x[:, -3] - x[:, -4]
        return cubic + self.out(h)


def count_parameters(m):
    return sum(p.numel() for p in m.parameters())


# ---- PhysAI safety layer: exact mirror of PhysAI_Safety.lean (integers) ----

def sat(lo, hi, x):
    return lo if x < lo else hi if hi < x else x


def decode(F, raw):
    return sat(-F, F, raw)


def select(cands, fallback, ok):
    for u in cands:
        if ok(u):
            return u
    return fallback


def shielded(F, raw, s, ok):
    d = decode(F, raw)
    # Lean Int division truncates toward zero; Python // floors. Match Lean.
    half = abs(d) // 2 if d >= 0 else -(abs(d) // 2)
    return select([d, half, 0], -s * F, ok)
