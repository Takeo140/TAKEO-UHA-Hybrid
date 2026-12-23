"""Action-conditioned control layer (Apache-2.0).

The hybrid predictor has no action input, so it cannot control anything.
This module adds the missing piece for one concrete plant — a torque-
controlled pendulum q'' = -sin(q) - 0.1 q' + u, |u| <= 3, dt = 0.025 s:

- ActionConditionedModel: learned one-step model (state, torque) ->
  next state, trained with multi-step rollout loss on random-excitation
  plus PD-policy trajectories.
- MPPIController: sampling MPC (512 candidates, horizon 25, warm-started
  mean, elite-weighted update) planning through the learned model.
  Torque is hard-saturated to [-3, 3] (cf. PhysAI_Safety.lean).
- PDController: tuned baseline.
- SensorMPCController: MPPI fed by the sensor layer (alpha-beta filter
  with outlier gating), so control runs on noisy / missing / spiky
  measurements rather than true state.

Honest scope: single synthetic pendulum, simulated sensors. This is a
predictor+planner prototype, not a safety-rated controller and not
validated on any real robot.
"""
import os

import numpy as np
import torch
import torch.nn as nn

from sensor import AlphaBetaFilter

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.025
U_MAX = 3.0


def true_step(s, u, dt=DT):
    q, dq = s[..., 0], s[..., 1]
    ddq = -np.sin(q) - 0.1 * dq + u
    dq2 = dq + dt * ddq
    return np.stack([q + dt * dq2, dq2], -1)


def _feats(s, u):
    q, dq = s[..., 0:1], s[..., 1:2]
    return torch.cat([q, dq, torch.sin(q), torch.cos(q), u], -1)


class ActionConditionedModel(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2))
        # start near "no change" so rollout training is stable
        with torch.no_grad():
            self.net[-1].weight.mul_(0.1)

    def forward(self, s, u):
        """s: (...,2), u: (...,1) -> next state (...,2)."""
        return s + self.net(_feats(s, u))

    @classmethod
    def load(cls, path=None):
        m = cls()
        m.load_state_dict(torch.load(
            path or os.path.join(HERE, "control_weights.pt"),
            map_location="cpu", weights_only=True))
        m.eval()
        return m


def collect_data(n=600, steps=200, seed=0):
    rng = np.random.default_rng(seed)
    S = np.zeros((n, steps, 2), np.float32)
    U = np.zeros((n, steps), np.float32)
    for i in range(n):
        s = np.array([rng.uniform(-2.2, 2.2), rng.uniform(-1.5, 1.5)])
        target = rng.uniform(-1.0, 1.0)
        u = 0.0
        mode = i % 3            # random / PD / mixed excitation
        for t in range(steps):
            if mode == 0:
                if t % 8 == 0:
                    u = rng.uniform(-U_MAX, U_MAX)
                u = float(np.clip(u + rng.normal(0, 0.1), -U_MAX, U_MAX))
            elif mode == 1:
                u = float(np.clip(6 * (target - s[0]) - 1.8 * s[1]
                                  + rng.normal(0, 0.3), -U_MAX, U_MAX))
            else:
                u = float(np.clip(3 * (target - s[0]) - 1.0 * s[1]
                                  + rng.normal(0, 0.8), -U_MAX, U_MAX))
            S[i, t] = s; U[i, t] = u
            s = true_step(s, u)
    return S, U


def train_model(epochs=400, seed=0, verbose=False):
    torch.manual_seed(seed)
    S, U = collect_data(seed=seed)
    s0 = torch.tensor(S[:, :-10].reshape(-1, 2))
    acts = torch.tensor(U[:, :-10].reshape(-1, 1))
    # multi-step targets: states t+1 .. t+10
    targets = torch.stack(
        [torch.tensor(S[:, k:k + S.shape[1] - 10].reshape(-1, 2))
         for k in range(1, 11)], 1)
    act_seq = torch.stack(
        [torch.tensor(U[:, k:k + S.shape[1] - 10].reshape(-1, 1))
         for k in range(0, 10)], 1)
    model = ActionConditionedModel()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        idx = torch.randperm(len(s0))[:8192]
        s = s0[idx]
        loss = 0.0
        for h in range(10):
            s = model(s, act_seq[idx, h])
            loss = loss + ((s - targets[idx, h]) ** 2).mean() * (0.9 ** h)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if verbose and ep % 100 == 0:
            print(ep, float(loss))
    return model


class PDController:
    def __init__(self, kp=6.0, kd=1.8):
        self.kp, self.kd = kp, kd

    def act(self, state, target):
        return float(np.clip(self.kp * (target - state[0])
                             - self.kd * state[1], -U_MAX, U_MAX))


class MPPIController:
    """Sampling MPC through the learned model, warm-started."""

    def __init__(self, model=None, horizon=25, candidates=512,
                 sigma=0.7, temp=0.05, seed=0, w_q=3.0, w_terminal=10.0,
                 w_u=0.01, w_du=0.02):
        self.model = model or ActionConditionedModel.load()
        self.H, self.N = horizon, candidates
        self.sigma, self.temp = sigma, temp
        self.w_q, self.w_terminal, self.w_u, self.w_du = w_q, w_terminal, w_u, w_du
        self.rng = np.random.default_rng(seed)
        self.mean = np.zeros(horizon, np.float32)

    def reset(self):
        self.mean[:] = 0

    def act(self, state, target):
        noise = self.rng.normal(0, self.sigma, (self.N, self.H)).astype(np.float32)
        cand = np.clip(self.mean[None] + noise, -U_MAX, U_MAX)
        cand[0] = self.mean                      # keep incumbent
        s = torch.tensor(np.tile(state, (self.N, 1)), dtype=torch.float32)
        costs = torch.zeros(self.N)
        prev_u = torch.zeros(self.N)
        with torch.no_grad():
            for h in range(self.H):
                u = torch.tensor(cand[:, h:h + 1])
                s = self.model(s, u)
                w = self.w_terminal if h == self.H - 1 else 1.0
                costs += w * (self.w_q * (s[:, 0] - target) ** 2
                              + 0.05 * s[:, 1] ** 2)
                costs += self.w_u * u[:, 0] ** 2 + self.w_du * (u[:, 0] - prev_u) ** 2
                prev_u = u[:, 0]
        weights = torch.softmax(-(costs - costs.min()) / self.temp, 0).numpy()
        self.mean = np.clip((weights[:, None] * cand).sum(0), -U_MAX, U_MAX)
        u0 = float(np.clip(self.mean[0], -U_MAX, U_MAX))   # safety saturation
        self.mean = np.concatenate([self.mean[1:], self.mean[-1:]])
        return u0


class SensorMPCController:
    """MPPI on filtered sensor measurements (noise/missing/outliers)."""

    def __init__(self, model=None, **mpc_kw):
        self.mpc = MPPIController(model, **mpc_kw)
        self.filter = AlphaBetaFilter(alpha=0.7, beta=0.05, gate_floor=0.3, dim=2)

    def reset(self):
        self.mpc.reset()
        self.filter.reset()

    def act(self, sample, target):
        """sample: (2,) raw measurement, NaN channels / None allowed."""
        state, flags = self.filter.step(
            None if sample is None else np.asarray(sample, float))
        if state is None:
            return 0.0, flags
        return self.mpc.act(state, target), flags
