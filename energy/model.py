"""TAKEO Discrete-Complex Energy AI (DCE-AI).

Energy-saving mechanism (not inference-time scaling -- the opposite):
- No attention. Sequence mixing is a diagonal complex linear recurrence
  h_t = a * h_{t-1} + u_t,  a = r * exp(i*theta), one complex channel
  per dimension: O(d) work per token and O(d) streaming state, versus
  a Transformer's O(L*d + d^2) per token with a growing KV cache.
- Discrete complex algebra: theta is quantized to multiples of 2*pi/16
  (16th roots of unity) with a straight-through estimator, so the state
  rotation is by a discrete phase. On integer/lookup hardware such a
  rotation is a table operation; in this FP32 reference implementation
  the measured saving comes from the algorithm (fewer MACs), and we say
  so plainly.
- Training uses the exact FFT convolution form of the recurrence
  (kernel k_t = a^t); inference can run recurrently one step at a time
  with identical results (tested).

Two heads share the core: physical-state prediction and character-level
generative language modelling.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PHASES = 16


def quantize_phase(theta):
    step = 2 * math.pi / PHASES
    q = torch.round(theta / step) * step
    return theta + (q - theta).detach()  # STE


class DiscreteComplexLayer(nn.Module):
    def __init__(self, d_model=128, d_complex=64):
        super().__init__()
        self.d_complex = d_complex
        self.in_proj = nn.Linear(d_model, 2 * d_complex)
        self.out_proj = nn.Linear(2 * d_complex, d_model)
        self.theta = nn.Parameter(torch.randn(d_complex) * 0.5)
        self.logit_r = nn.Parameter(torch.full((d_complex,), 2.0))
        self.bias = nn.Parameter(torch.zeros(d_complex))
        self.norm = nn.LayerNorm(d_model)

    def _a(self):
        r = torch.sigmoid(self.logit_r) * 0.999
        return torch.polar(r, quantize_phase(self.theta))

    def forward(self, x):  # x: (B, L, d_model) -> same, causal FFT convolution
        B, L, _ = x.shape
        u = self.in_proj(x)
        u = torch.complex(u[..., : self.d_complex], u[..., self.d_complex:])
        a = self._a()
        t = torch.arange(L, device=x.device)
        kernel = a.unsqueeze(1) ** t.unsqueeze(0)          # (d_c, L)
        n = 2 * L
        U = torch.fft.fft(u.transpose(1, 2), n=n)          # (B, d_c, n)
        K = torch.fft.fft(kernel, n=n)
        y = torch.fft.ifft(U * K.unsqueeze(0), n=n)[..., :L].transpose(1, 2)
        mag = y.abs()
        scale = F.relu(mag + self.bias) / (mag + 1e-6)     # modReLU
        y = y * scale
        out = self.out_proj(torch.cat([y.real, y.imag], dim=-1))
        return self.norm(x + out)

    def step(self, x, h=None):
        """One recurrent step. x: (B, d_model); h: (B, d_c) complex state."""
        u = self.in_proj(x)
        u = torch.complex(u[..., : self.d_complex], u[..., self.d_complex:])
        if h is None:
            h = torch.zeros_like(u)
        h = self._a() * h + u
        mag = h.abs()
        y = h * (F.relu(mag + self.bias) / (mag + 1e-6))
        out = self.out_proj(torch.cat([y.real, y.imag], dim=-1))
        return self.norm(x + out), h

    def macs_per_token(self, d_model):
        # in+out projections + diagonal complex multiply (4 real mults/channel)
        return 2 * d_model * 2 * self.d_complex + 4 * self.d_complex


class DCECore(nn.Module):
    def __init__(self, d_model=128, d_complex=64, layers=2):
        super().__init__()
        self.d_model, self.d_complex = d_model, d_complex
        self.layers = nn.ModuleList(
            DiscreteComplexLayer(d_model, d_complex) for _ in range(layers))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def macs_per_token(self):
        return sum(l.macs_per_token(self.d_model) for l in self.layers)


class DCEPhysical(nn.Module):
    """Window of states (B, L, state_dim) -> next state (B, state_dim)."""
    def __init__(self, state_dim=4, d_model=128, d_complex=64, layers=2):
        super().__init__()
        self.embed = nn.Linear(state_dim, d_model)
        self.core = DCECore(d_model, d_complex, layers)
        self.head = nn.Linear(d_model, state_dim)

    def forward(self, x):
        h = self.core(self.embed(x))
        # linear-extrapolation residual, as in the earlier TAKEO models
        extra = 2 * x[:, -1] - x[:, -2]
        return extra + self.head(h[:, -1])

    def macs_per_window_token(self):
        return (self.embed.weight.numel() + self.core.macs_per_token()
                + self.head.weight.numel())


class DCEGenerative(nn.Module):
    """Character-level generative model: token ids -> next-token logits."""
    def __init__(self, vocab, d_model=128, d_complex=64, layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.core = DCECore(d_model, d_complex, layers)
        self.head = nn.Linear(d_model, vocab)

    def forward(self, ids):
        return self.head(self.core(self.embed(ids)))

    @torch.no_grad()
    def generate(self, prompt_ids, length=200, temperature=0.7, seed=1):
        g = torch.Generator().manual_seed(seed)
        ids = list(prompt_ids)
        for _ in range(length):
            logits = self.forward(torch.tensor([ids[-64:]]))[0, -1]
            probs = F.softmax(logits / temperature, dim=-1)
            ids.append(int(torch.multinomial(probs, 1, generator=g)))
        return ids

    def macs_per_token(self):
        return self.core.macs_per_token() + self.head.weight.numel()


class TransformerBaseline(nn.Module):
    """Standard causal Transformer, d_model=128, 3 layers, 4 heads
    (same size class as tiny-english-transformer / tiny-physical-transformer)."""
    def __init__(self, vocab=None, state_dim=None, d_model=128, layers=3,
                 heads=4, max_len=128):
        super().__init__()
        self.vocab, self.state_dim = vocab, state_dim
        self.d_model, self.layers_n, self.heads = d_model, layers, heads
        if vocab:
            self.embed = nn.Embedding(vocab, d_model)
        else:
            self.embed = nn.Linear(state_dim, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        enc = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model,
                                         batch_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d_model, vocab if vocab else state_dim)

    def forward(self, x):
        L = x.shape[1]
        h = self.embed(x) + self.pos(torch.arange(L, device=x.device))
        mask = nn.Transformer.generate_square_subsequent_mask(L, device=x.device)
        h = self.enc(h, mask=mask)
        if self.vocab:
            return self.head(h)
        extra = 2 * x[:, -1] - x[:, -2]
        return extra + self.head(h[:, -1])

    def macs_per_token(self, context):
        d = self.d_model
        per_layer = 12 * d * d + 2 * context * d  # QKV+out, MLP(4x), attention
        head = self.head.weight.numel()
        embed = 0 if self.vocab else self.embed.weight.numel()
        return self.layers_n * per_layer + head + embed


def count_params(m):
    return sum(p.numel() for p in m.parameters())
