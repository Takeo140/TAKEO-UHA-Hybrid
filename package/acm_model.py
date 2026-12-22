"""ACM-TY (Abstract Computation Model -- Takeo Yamamoto) as a trainable,
evolving AI. Local prototype, 2026-12-22.

Source: Lean 4 blueprint pasted by the author (UHA x BSCM x DIFD x GIFE
x Evolution). The Lean text was not compiled in this build; this module
implements its intended semantics in two layers:

1. Exact integer mirror (top half): U64 = Z/2^64 arithmetic for UHA
   add/smul/mulWith/norm, BSCM delta/controlStep/entropy, DIFD
   clip/decay/normalize/CFL/diffuse, envChanged / argmaxEntity /
   stepTakeo. Tested in tests/test_acm_ty.py.

2. Differentiable relaxation (ACMTY, bottom half): modular arithmetic
   is not differentiable, so coords are relaxed U64 -> R while keeping
   the architecture:
     - GIFE Entity/FieldState -> a population of E entities, each with
       state h_e in R^n, a learned genome vector, and a BSCM discrete
       scalar; Topology -> learned connection matrix (softmax rows),
       viscosity / curvature scalars.
     - DIFD fluidUpdate -> per step: diffuse (topology-weighted average
       of neighbours) + vortex (decayed curvature * h) + pressure
       (capped-entropy * h), gated by a soft CFL condition
       (norm(diffuse) < viscosity^2), else keep state.
     - UHA mulWith -> bilinear hyperalgebra product with learned
       structure constants C[j,k,i], F(h) = h*h (+ linear/constant).
     - Unified discrete<->continuous -> BSCM discrete scalar scales
       the continuous state (entropy surrogate); the continuous norm
       feeds back through a delta surrogate (s/2 + 1/4, the average of
       the even/odd branches of BSCM.delta).
     - Evolution.adapt -> per-entity adaptation shift driven by field
       entropy. Evolution.mutate/select and EvolutionCore.fitness are
       realised at population level in train.py as a (1+lambda)
       evolution strategy over genome/topology/scalar parameters.
     - Takeo evolution (stepTakeo) -> soft version: if field entropy
       changed enough (envChanged surrogate), pooling collapses toward
       the argmax-fitness entity (softmax over a learned fitness
       head); otherwise entities are pooled by mean. The Lean version
       returns the previous state unchanged when the environment is
       unchanged; the soft pooling is an analogue, not identical.
   Input: window of 16 states + finite differences. Output: correction
   to cubic extrapolation (same readout convention as UHA-PhysAI).
"""
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

MOD = 1 << 64


def u64(x):
    return x % MOD


# ---------------------------------------------------------------- UHA --
def uha_add(x, y):
    return [u64(a + b) for a, b in zip(x, y)]


def uha_smul(a, x):
    return [u64(a * b) for b in x]


def uha_mul_with(c, x, y):
    """c[j][k] is a coord vector; (x*y)_i = sum_jk x_j y_k c[j][k][i]."""
    n = len(x)
    return [u64(sum(x[j] * y[k] * c[j][k][i]
                     for j in range(n) for k in range(n)))
            for i in range(n)]


def uha_norm(x):
    return u64(sum(a * a for a in x))


# --------------------------------------------------------------- BSCM --
def bscm_delta(s):
    s = u64(s)
    return s // 2 if s % 2 == 0 else (s + 1) // 2


def bscm_control_step(current_state, external_input):
    return bscm_delta(u64(current_state + external_input))


def bscm_entropy(s):
    s = u64(s)
    return (s & 255) + ((s >> 8) & 255)


# --------------------------------------------------------------- DIFD --
def clip_viscosity(v):
    return 1_000_000 if v > 1_000_000 else v


def decay_vortex(c):
    return c // 2


def normalize_pressure(p):
    return 10 ** 12 if p > 10 ** 12 else p


def cfl(vel, visc):
    return uha_norm(vel) < visc * visc


def difd_diffuse(conn, entity_id, state, neighbors):
    """neighbors: list of (id, state). conn(i, j) -> weight (U64).
    Mirrors DIFD.diffuse; modular inverse exists only for odd norm --
    if the norm is not a unit mod 2^64 the Lean `norm^-1` has no
    inverse either, so we return the entity state (documented
    deviation; the blueprint does not specify this case)."""
    n = len(state)
    total = [0] * n
    norm = 0
    for nb_id, nb_state in neighbors:
        w = conn(entity_id, nb_id)
        total = uha_add(total, uha_smul(w, nb_state))
        norm = u64(norm + w)
    if norm == 0 or math.gcd(norm, MOD) != 1:
        return list(state)
    return uha_smul(pow(norm, -1, MOD), total)


# ------------------------------------------------- GIFE / Takeo evol. --
@dataclass
class Entity:
    id: int
    state: list
    energy: int = 0
    mood: int = 0
    genome: int = 0
    discrete: int = 0


@dataclass
class FieldState:
    entities: list
    entropy: int
    viscosity: int
    curvature: int


def env_changed(prev, curr):
    return (prev.entropy != curr.entropy
            or prev.viscosity != curr.viscosity
            or prev.curvature != curr.curvature)


def argmax_entity(fitness, diversity, env):
    if not diversity:
        return Entity(id=0, state=[])
    best = diversity[0]
    for cand in diversity[1:]:
        if fitness(cand, env) > fitness(best, env):
            best = cand
    return best


def step_takeo(fitness, diversity, prev, curr):
    """Environment-change-only evolution: collapse to the fittest
    entity when the environment changed, else keep previous state."""
    if env_changed(prev, curr):
        best = argmax_entity(fitness, diversity, curr)
        return FieldState(entities=[best], entropy=curr.entropy,
                          viscosity=curr.viscosity,
                          curvature=curr.curvature)
    return prev


# ------------------------------------------- differentiable ACM-TY AI --
class ACMTY(nn.Module):
    """Evolution-field physical AI: E entities diffuse / interact via
    DIFD, transform via the UHA bilinear product, carry BSCM discrete
    state, and pool via soft Takeo evolution."""

    def __init__(self, n=32, entities=4, steps=6, window=16, genome_dim=8):
        super().__init__()
        self.n, self.entities, self.steps, self.window = n, entities, steps, window
        in_dim = window * 4 + 12
        self.in_proj = nn.Linear(in_dim, n)
        self.entity_emb = nn.Parameter(torch.randn(entities, n) * 0.1)
        self.genome = nn.Parameter(torch.randn(entities, genome_dim) * 0.5)
        self.genome_proj = nn.Linear(genome_dim, n)
        # UHA structure constants C[j,k,i]
        self.C = nn.Parameter(torch.randn(n, n, n) / n)
        self.lin = nn.Parameter(torch.randn(n, n) * (1.0 / n ** 0.5) * 0.5)
        self.bias = nn.Parameter(torch.zeros(n))
        # GIFE Topology
        self.topology_logits = nn.Parameter(
            torch.eye(entities) * 2.0)  # self-connection bias at init
        self.viscosity_logit = nn.Parameter(torch.tensor(0.0))
        self.curvature_logit = nn.Parameter(torch.tensor(0.0))
        # BSCM discrete state per entity + Evolution.adapt scale
        self.discrete_init = nn.Parameter(torch.zeros(entities))
        self.adapt_scale = nn.Parameter(torch.zeros(entities))
        # EvolutionCore fitness head
        self.fitness_head = nn.Linear(n, 1)
        self.out = nn.Linear(n, 4)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def features(self, x):
        d1 = (x[:, -1] - x[:, -2]) * 10.0
        d2 = ((x[:, -1] - x[:, -2]) - (x[:, -2] - x[:, -3])) * 10.0
        d3 = (((x[:, -1] - x[:, -2]) - (x[:, -2] - x[:, -3]))
              - ((x[:, -2] - x[:, -3]) - (x[:, -3] - x[:, -4]))) * 10.0
        return torch.cat([x.reshape(x.shape[0], -1), d1, d2, d3], dim=-1)

    def _uha_F(self, h):
        # h: (B, E, n); quad_i = sum_jk h_j h_k C[j,k,i]
        B, E, n = h.shape
        outer = (h.unsqueeze(-1) * h.unsqueeze(-2)).reshape(B * E, n * n)
        quad = outer @ self.C.reshape(n * n, n)
        quad = quad.reshape(B, E, n)
        return quad + h @ self.lin.T + self.bias

    def forward(self, x):
        B = x.shape[0]
        base = torch.tanh(self.in_proj(self.features(x)))          # (B,n)
        h = (base.unsqueeze(1) + self.entity_emb.unsqueeze(0)
             + self.genome_proj(self.genome).unsqueeze(0))          # (B,E,n)
        discrete = self.discrete_init.unsqueeze(0).expand(B, -1)    # (B,E)
        prev_entropy = (h * h).mean(dim=(1, 2))                     # (B,)

        conn = torch.softmax(self.topology_logits, dim=-1)          # (E,E)
        viscosity = torch.nn.functional.softplus(self.viscosity_logit) + 0.1
        vortex_decay = 0.5 * torch.sigmoid(self.curvature_logit)    # decayVortex analogue

        for _ in range(self.steps):
            entropy = (h * h).mean(dim=(1, 2))                      # (B,)
            # DIFD.diffuse: topology-weighted neighbour average
            diffuse = torch.einsum('ij,bjn->bin', conn, h)
            # DIFD.vortex / pressure (capped entropy analogue)
            pressure_scale = 0.1 * torch.tanh(entropy).view(B, 1, 1)
            fluid = diffuse + vortex_decay * h + pressure_scale * h
            # soft CFL gate: keep state if norm(diffuse) >= viscosity^2
            gate = torch.sigmoid(
                (viscosity ** 2 - (diffuse * diffuse).mean(dim=(1, 2))) / 0.1
            ).view(B, 1, 1)
            fluid = gate * fluid + (1 - gate) * h
            # UHA product on RMS-normalised fluid state
            hn = fluid / torch.sqrt((fluid * fluid).mean(dim=-1, keepdim=True) + 1e-6)
            f = self._uha_F(hn)
            # Unified.discreteToContinuous: BSCM entropy surrogate scale
            scale = (0.5 + 0.5 * torch.sigmoid(discrete)).unsqueeze(-1)
            cont = scale * f
            h = h + 0.5 * (cont - h)
            # Evolution.adapt: entropy-driven per-entity shift
            h = h + (self.adapt_scale.view(1, -1, 1)
                     * torch.tanh(entropy).view(B, 1, 1) * 0.1)
            # Unified.continuousToDiscrete via BSCM controlStep surrogate
            norm_e = (h * h).mean(dim=-1)                           # (B,E)
            discrete = 0.5 * (discrete + norm_e) + 0.25

        # Takeo evolution pooling (soft stepTakeo)
        entropy_now = (h * h).mean(dim=(1, 2))
        env_gate = torch.sigmoid(
            (torch.abs(entropy_now - prev_entropy) - 0.1) * 10.0).view(B, 1)
        fitness = self.fitness_head(h).squeeze(-1)                  # (B,E)
        best_w = torch.softmax(fitness / 2.0, dim=1)
        pooled_best = (best_w.unsqueeze(-1) * h).sum(dim=1)
        pooled_mean = h.mean(dim=1)
        pooled = (1 - env_gate) * pooled_mean + env_gate * pooled_best

        cubic = 4 * x[:, -1] - 6 * x[:, -2] + 4 * x[:, -3] - x[:, -4]
        return cubic + self.out(pooled)


# Parameters the outer evolution strategy mutates (genome / topology /
# field scalars / fitness / readout bias). The UHA structure constants
# and projections are gradient-trained only.
EVOLVABLE = {
    'genome': 0.05,
    'entity_emb': 0.02,
    'topology_logits': 0.05,
    'viscosity_logit': 0.05,
    'curvature_logit': 0.05,
    'discrete_init': 0.05,
    'adapt_scale': 0.02,
    'fitness_head.weight': 0.02,
    'fitness_head.bias': 0.02,
    'out.bias': 0.0002,
}


def count_parameters(m):
    return sum(p.numel() for p in m.parameters())
