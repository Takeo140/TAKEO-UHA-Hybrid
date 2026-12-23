"""Train DCE-AI (physical + generative) and matched Transformer baselines.
Same data, same step budget for each pair. Writes metrics.json + weights."""
import json, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import DCEPhysical, DCEGenerative, TransformerBaseline, count_params

torch.set_num_threads(4)

# ---------- physical data: 5 synthetic systems, RK4, dt=0.025 ----------
def deriv(sys, s):
    if sys == 0:   # pendulum
        return np.array([s[1], -9.8 * np.sin(s[0]) - 0.1 * s[1], 0, 0])
    if sys == 1:   # damped oscillator
        return np.array([s[1], -4 * s[0] - 0.3 * s[1], s[3], -9 * s[2] - 0.2 * s[3]])
    if sys == 2:   # projectile with drag
        v = np.hypot(s[1], s[3])
        return np.array([s[1], -0.05 * v * s[1], s[3], -9.8 - 0.05 * v * s[3]])
    if sys == 3:   # orbit
        r = max(np.hypot(s[0], s[2]), 0.2)
        return np.array([s[1], -s[0] / r**3, s[3], -s[2] / r**3])
    # Lorenz (x,y,z,0) scaled
    return np.array([10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1],
                     s[0] * s[1] - 8 / 3 * s[2], 0]) * 0.1

def make_traj(rng, n=200):
    sys = int(rng.integers(5))
    s = rng.normal(0, 0.7, 4); s[2] = abs(s[2]) + 0.5
    if sys == 4:
        s = np.array([rng.normal(0, 5), rng.normal(0, 5), 25 + rng.normal(0, 5), 0.0])
    out, dt = [], 0.025
    for _ in range(n):
        out.append(s.copy())
        k1 = deriv(sys, s); k2 = deriv(sys, s + dt/2*k1)
        k3 = deriv(sys, s + dt/2*k2); k4 = deriv(sys, s + dt*k3)
        s = s + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    return np.array(out, dtype=np.float32), sys

def windows(seed, n_traj, win=16):
    rng = np.random.default_rng(seed)
    X, Y, S = [], [], []
    for _ in range(n_traj):
        tr, sys = make_traj(rng)
        for i in range(0, len(tr) - win, 4):
            X.append(tr[i:i+win]); Y.append(tr[i+win]); S.append(sys)
    return np.array(X), np.array(Y), np.array(S)

def train_physical(model, X, Y, steps=600, bs=64, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(len(Xt), (bs,), generator=g)
        loss = F.mse_loss(model(Xt[idx]), Yt[idx])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    return model

@torch.no_grad()
def rmse(model, X, Y, bs=256):
    preds = [model(torch.tensor(X[i:i+bs])).numpy() for i in range(0, len(X), bs)]
    return float(np.sqrt(np.mean((np.concatenate(preds) - Y) ** 2)))

# ---------- language data ----------
def load_corpus():
    text = open("../tiny-english-lm/corpus-v2.txt", encoding="utf-8",
                errors="ignore").read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    split = int(len(data) * 0.95)
    return chars, data[:split], data[split:]

def train_language(model, data, steps=800, bs=32, seq=64, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        ix = torch.randint(len(data) - seq - 1, (bs,), generator=g)
        x = torch.stack([torch.tensor(data[i:i+seq]) for i in ix])
        y = torch.stack([torch.tensor(data[i+1:i+seq+1]) for i in ix])
        loss = F.cross_entropy(model(x).reshape(-1, model.head.out_features),
                               y.reshape(-1))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    return model

@torch.no_grad()
def val_loss(model, data, seq=64, batches=40):
    g = torch.Generator().manual_seed(123)
    tot = 0.0
    for _ in range(batches):
        ix = torch.randint(len(data) - seq - 1, (32,), generator=g)
        x = torch.stack([torch.tensor(data[i:i+seq]) for i in ix])
        y = torch.stack([torch.tensor(data[i+1:i+seq+1]) for i in ix])
        tot += F.cross_entropy(model(x).reshape(-1, model.head.out_features),
                               y.reshape(-1)).item()
    return tot / batches

def bench(fn, reps=30):
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000  # ms

def main():
    m = {}
    # ----- physical -----
    Xtr, Ytr, _ = windows(42, 1200)
    Xte, Yte, _ = windows(999, 250)
    mu, sd = Xtr.reshape(-1, 4).mean(0), Xtr.reshape(-1, 4).std(0) + 1e-6
    Xn = (Xtr - mu) / sd; Yn = (Ytr - mu) / sd
    Xtn = (Xte - mu) / sd; Ytn = (Yte - mu) / sd
    persist = float(np.sqrt(np.mean((Xtn[:, -1] - Ytn) ** 2)))
    phys = {}
    for name, model in [("dce", DCEPhysical()), ("transformer", TransformerBaseline(state_dim=4))]:
        t0 = time.time()
        train_physical(model, Xn, Yn)
        phys[name] = {"params": count_params(model),
                      "test_rmse": rmse(model, Xtn, Ytn),
                      "train_sec": round(time.time() - t0, 1),
                      "macs_per_token_ctx16": int(model.macs_per_window_token())
                      if name == "dce" else int(model.macs_per_token(16))}
        torch.save(model.state_dict(), f"physical_{name}.pt")
        print("physical", name, phys[name], flush=True)
    phys["persistence_rmse"] = persist
    phys["test_windows"] = int(len(Xtn))
    # latency: batch 32, window 16
    xb = torch.tensor(Xtn[:32])
    for name, model in [("dce", DCEPhysical()), ("transformer", TransformerBaseline(state_dim=4))]:
        model.load_state_dict(torch.load(f"physical_{name}.pt")); model.eval()
        with torch.no_grad():
            phys[name]["latency_ms_batch32"] = round(bench(lambda: model(xb)), 3)
    m["physical"] = phys

    # ----- generative -----
    chars, tr, va = load_corpus()
    vocab = len(chars)
    gen = {}
    models = {}
    for name, model in [("dce", DCEGenerative(vocab)), ("transformer", TransformerBaseline(vocab=vocab))]:
        t0 = time.time()
        train_language(model, tr)
        gen[name] = {"params": count_params(model),
                     "val_loss": round(val_loss(model, va), 4),
                     "train_sec": round(time.time() - t0, 1),
                     "macs_per_token_ctx64": int(model.macs_per_token())
                     if name == "dce" else int(model.macs_per_token(64))}
        torch.save(model.state_dict(), f"generative_{name}.pt")
        models[name] = model
        print("generative", name, gen[name], flush=True)
    gen["vocab"] = vocab
    xb = torch.randint(vocab, (32, 64))
    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            gen[name]["latency_ms_batch32_seq64"] = round(bench(lambda: model(xb)), 3)
    # sample from DCE
    stoi = {c: i for i, c in enumerate(chars)}
    prompt = [stoi[c] for c in "The music"]
    ids = models["dce"].generate(prompt, length=200, temperature=0.7, seed=1)
    gen["dce_sample"] = "".join(chars[i] for i in ids)
    m["generative"] = gen

    m["energy_note"] = ("MACs/token is an analytic count; latency measured on this CPU. "
                        "No power meter available, so joules are not claimed; relative "
                        "energy is expected to track MACs on comparable hardware.")
    json.dump(m, open("metrics.json", "w"), indent=2)
    print(json.dumps(m, indent=2))

if __name__ == "__main__":
    main()
