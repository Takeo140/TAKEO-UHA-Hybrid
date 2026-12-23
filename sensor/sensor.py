"""Practical sensor-input layer for TAKEO-UHA Hybrid (Apache-2.0).

Real sensors do not deliver the clean 16x4 state windows the hybrid model
was trained on. This module sits in front of it:

- Calibration: per-channel affine map raw sensor units -> model units
  (gain/offset), fittable from paired raw/reference samples.
- Missing data: NaN channels and dropped frames are bridged by the
  filter's own prediction (alpha-beta / steady-state Kalman form).
- Outliers: innovation gating -- a sample far from the filter prediction
  (relative to the online noise estimate) is rejected as a spike and
  replaced by the prediction.
- Noise: causal alpha-beta smoothing; the estimated noise level also
  damps the hybrid's cubic corrector, which is exact on clean synthetic
  dynamics but amplifies sensor noise.
- Streaming API: push one sample (or None for a dropped frame) at a
  time, get the next-state prediction plus quality flags. Timestamps
  are optional; gaps longer than one step are filled with predictions.
- Dead-channel snapping: channels that stay ~0 (e.g. unused state dims)
  are snapped to exactly 0 so the model's pattern gating still works
  under noise.

This is a predictor front-end, not a controller and not safety-rated.
"""
from collections import deque

import numpy as np

WINDOW = 16
DIM = 4


class Calibrator:
    """Per-channel affine calibration: model = (raw - offset) * gain."""

    def __init__(self, gain=None, offset=None, dim=DIM):
        self.dim = dim
        self.gain = np.ones(dim) if gain is None else np.asarray(gain, float).copy()
        self.offset = np.zeros(dim) if offset is None else np.asarray(offset, float).copy()

    def apply(self, raw):
        return (np.asarray(raw, float) - self.offset) * self.gain

    @classmethod
    def fit(cls, raw, reference):
        """Least-squares affine fit from paired samples (N,4) each.

        Channels with (near-)constant raw values keep gain 1 and take the
        mean difference as offset. NaN pairs are ignored per channel.
        """
        raw = np.asarray(raw, float); ref = np.asarray(reference, float)
        dim = raw.shape[1]
        gain = np.ones(dim); offset = np.zeros(dim)
        for c in range(dim):
            ok = np.isfinite(raw[:, c]) & np.isfinite(ref[:, c])
            if ok.sum() < 2:
                continue
            x, y = raw[ok, c], ref[ok, c]
            if x.std() < 1e-9:
                offset[c] = x.mean() - y.mean()
                continue
            a, b = np.polyfit(x, y, 1)          # y = a*x + b
            gain[c] = a
            offset[c] = -b / a if a != 0 else 0.0
        return cls(gain, offset, dim=dim)


class AlphaBetaFilter:
    """Causal per-channel alpha-beta filter with innovation gating."""

    def __init__(self, alpha=0.55, beta=0.12, gate_k=5.0, gate_floor=0.08,
                 sigma0=0.02, dim=DIM):
        self.dim = dim
        self.alpha, self.beta = alpha, beta
        self.gate_k, self.gate_floor = gate_k, gate_floor
        self.s = None                 # filtered state
        self.v = np.zeros(dim)        # per-step velocity
        self.sigma = np.full(dim, sigma0)   # online noise estimate
        self.n_outlier = 0
        self.n_missing = 0
        self.n_seen = 0

    def reset(self):
        self.__init__(self.alpha, self.beta, self.gate_k, self.gate_floor, dim=self.dim)

    def step(self, x):
        """x: (4,) calibrated sample, NaN = missing channel, or None =
        dropped frame. Returns (filtered_state, flags dict)."""
        flags = {"missing": False, "outlier_channels": []}
        if self.s is None:
            if x is None or not np.isfinite(x).any():
                flags["missing"] = True
                return None, flags
            self.s = np.where(np.isfinite(x), x, 0.0)
            self.n_seen += 1
            return self.s.copy(), flags
        pred = self.s + self.v
        if x is None:
            x = np.full(self.dim, np.nan)
        x = np.asarray(x, float)
        resid = x - pred
        gate = np.maximum(self.gate_k * self.sigma, self.gate_floor)
        outlier = np.isfinite(resid) & (np.abs(resid) > gate)
        missing = ~np.isfinite(x)
        if missing.any():
            flags["missing"] = True
            self.n_missing += int(missing.sum())
        if outlier.any():
            flags["outlier_channels"] = np.where(outlier)[0].tolist()
            self.n_outlier += int(outlier.sum())
        accept = ~(missing | outlier)
        # update noise estimate only from accepted innovations
        if accept.any():
            self.sigma[accept] = 0.95 * self.sigma[accept] + \
                0.05 * np.abs(resid[accept]) / 0.8
            self.sigma = np.clip(self.sigma, 0.002, 0.5)
        r = np.where(accept, resid, 0.0)
        self.s = pred + self.alpha * r
        self.v = self.v + self.beta * r
        self.n_seen += 1
        return self.s.copy(), flags


class SensorStreamPredictor:
    """Streaming predictor: push samples, get next-state predictions.

    Raw samples are buffered (16); each push cleans the window
    (interpolate missing -> Hampel spikes -> Savitzky-Golay -> dead
    snap) and runs the hybrid with a noise-damped corrector.
    """

    def __init__(self, model=None, calibrator=None, dt=0.025, head=None):
        if model is None:
            from hybrid import HybridPhysicalAI
            model = HybridPhysicalAI()
        self.model = model
        self.head = head
        self.calibrator = calibrator or Calibrator()
        self.dt = dt
        self.buffer = deque(maxlen=WINDOW)
        self.last_t = None
        self.n_pushed = 0
        self.n_missing_cells = 0

    def reset(self):
        self.buffer.clear()
        self.last_t = None
        self.n_pushed = 0
        self.n_missing_cells = 0

    def push(self, sample=None, timestamp=None):
        """Push one raw sample (4,) / None (dropped frame)."""
        if timestamp is not None and self.last_t is not None:
            gap = int(round((timestamp - self.last_t) / self.dt)) - 1
            for _ in range(max(0, min(gap, WINDOW))):
                self._push_one(None)
        if timestamp is not None:
            self.last_t = timestamp
        return self._push_one(sample)

    def _push_one(self, sample):
        self.n_pushed += 1
        row = np.full(DIM, np.nan) if sample is None else np.asarray(sample, float)
        flags = {"missing": bool(not np.isfinite(row).all()),
                 "outlier_channels": []}
        if self.buffer:
            prev = self.buffer[-1]
            jump = np.abs(row - prev)
            flags["outlier_channels"] = np.where(
                np.isfinite(jump) & (jump > 0.35))[0].tolist()
        self.n_missing_cells += int((~np.isfinite(row)).sum())
        self.buffer.append(row)
        ready = len(self.buffer) == WINDOW
        pred, sigma, scale = None, np.zeros(DIM), 1.0
        if ready:
            raw = np.stack(self.buffer)[None]
            w, sigma_w = clean_windows_batch(raw, self.calibrator)
            sigma = sigma_w[0]
            scale = float(np.clip((np.median(sigma) - 0.002) / 0.01, 0, 1))
            if self.head is None:
                try:
                    from robust import DirectRobustModel
                    self.head = DirectRobustModel.load()
                except Exception:
                    self.head = False
            if self.head:
                from robust import predict_robust
                raw_cal = (raw - self.calibrator.offset) * self.calibrator.gain
                pred = predict_robust(self.model, self.head, raw_cal, w,
                                      sigma_w)[0]
            else:
                pred = self.model.predict(w.astype(np.float32))[0].cpu().numpy()
            pred = np.clip(pred, -10.0, 10.0)
        bad = self.n_missing_cells / max(1, self.n_pushed * DIM)
        quality = float(np.clip(1.0 - 3.0 * bad, 0.0, 1.0)) if ready else 0.0
        return {"prediction": pred, "ready": ready, "quality": quality,
                "flags": flags, "sigma": sigma, "corrector_scale": scale}

    def rollout(self, horizon=10):
        if len(self.buffer) < WINDOW:
            return None
        w, sigma_w = clean_windows_batch(
            np.stack(self.buffer)[None], self.calibrator)
        scale = float(np.clip(1.0 - (np.median(sigma_w[0]) - 0.005) / 0.04, 0, 1))
        return self.model.rollout(
            w.astype(np.float32), horizon,
            corrector_scale=scale)[0].cpu().numpy()


def clean_window_batch(window, calibrator=None, **filter_kw):
    """Offline convenience: run the causal filter over a (T,4) window
    (NaNs allowed) and return the cleaned (T,4) array."""
    cal = calibrator or Calibrator()
    f = AlphaBetaFilter(**filter_kw)
    out = []
    for row in np.asarray(window, float):
        state, _ = f.step(cal.apply(row))
        out.append(np.zeros(DIM) if state is None else state)
    return np.stack(out)


def _sg_weight_matrix(n=WINDOW, win=7, poly=3):
    """Weights W[i] such that sum_j W[i,j]*x[j] is the local polynomial
    (least squares, degree `poly`, `win` nearest points) value at i."""
    W = np.zeros((n, n))
    half = win // 2
    for i in range(n):
        lo = min(max(0, i - half), n - win)
        idx = np.arange(lo, lo + win)
        A = np.vander(idx - i, poly + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(A, np.eye(win), rcond=None)
        W[i, idx] = coef[0]
    return W


_SG_CACHE = {}

def _sg(win, poly):
    if (win, poly) not in _SG_CACHE:
        _SG_CACHE[(win, poly)] = _sg_weight_matrix(WINDOW, win, poly)
    return _SG_CACHE[(win, poly)]


def estimate_sigma(window):
    """Robust noise estimate from second differences. window (...,T,D)."""
    d2 = window[..., 2:, :] - 2 * window[..., 1:-1, :] + window[..., :-2, :]
    mad = np.nanmedian(np.abs(d2 - np.nanmedian(d2, axis=-2, keepdims=True)),
                       axis=-2)
    return 1.4826 * mad / np.sqrt(6)


def clean_windows_batch(windows, calibrator=None, sg_win=5, sg_poly=2,
                        blend_max=0.85):
    """Clean corrupted windows (N,16,4) with NaNs/spikes/noise.

    Steps: calibrate -> interpolate missing -> Hampel spike replacement
    -> Savitzky-Golay smoothing -> dead-channel snap.
    Returns (cleaned, sigma_per_window_channel).
    """
    cal = calibrator or Calibrator()
    w = (np.asarray(windows, float) - cal.offset) * cal.gain
    n, t, d = w.shape
    sigma = np.nan_to_num(estimate_sigma(w), nan=0.03)
    # interpolate missing per window/channel
    x_idx = np.arange(t)
    flat = w.reshape(-1, t)
    for i in range(len(flat)):
        row = flat[i]
        ok = np.isfinite(row)
        if ok.sum() == 0:
            flat[i] = 0.0
        elif ok.sum() < t:
            flat[i] = np.interp(x_idx, x_idx[ok], row[ok])
    w = flat.reshape(n, t, d)
    # Spike removal, two stages. Stage 1: rolling median (size 5,
    # reflect padding) with a high threshold scaled by noise and by
    # true dynamics increments, catching large spikes without touching
    # fast-but-real motion (Lorenz). Stage 2: deviation from neighbour
    # interpolation, threshold scaled by robust curvature.
    inc = np.nanmedian(np.abs(np.diff(w, axis=1)), axis=1)
    thresh = np.maximum(np.maximum(10.0 * sigma, 8.0 * inc), 0.15)[:, None, :]
    for _ in range(2):
        pad = np.pad(w, ((0, 0), (2, 2), (0, 0)), mode="reflect")
        med = np.median(np.stack([pad[:, k:k + t] for k in range(5)], 2), 2)
        w = np.where(np.abs(w - med) > thresh, med, w)
    curv = np.median(np.abs(w[:, 2:] - 2 * w[:, 1:-1] + w[:, :-2]), axis=1)
    thresh2 = np.maximum(np.maximum(6.0 * sigma, 4.0 * curv), 0.06)[:, None, :]
    for _ in range(2):
        pred = np.empty_like(w)
        pred[:, 1:-1] = (w[:, :-2] + w[:, 2:]) / 2
        pred[:, 0] = 2 * w[:, 1] - w[:, 2]
        pred[:, -1] = 2 * w[:, -2] - w[:, -3]
        w = np.where(np.abs(w - pred) > thresh2, pred, w)
    w = np.clip(w, -12.0, 12.0)
    # Savitzky-Golay smoothing, blended by estimated noise level so
    # clean input passes through (nearly) untouched
    w_sg = np.einsum("ij,njd->nid", _sg(sg_win, sg_poly), w)
    blend = np.clip(np.median(sigma, 1) / 0.03, 0, 1) * blend_max
    w = (1 - blend[:, None, None]) * w + blend[:, None, None] * w_sg
    # dead-channel snap
    rms = np.sqrt((w ** 2).mean(1))
    dead = (rms < np.maximum(0.02, 1.5 * sigma)) & \
           (w.std(1) < np.maximum(0.015, 1.2 * sigma))
    w[dead[:, None, :].repeat(t, 1)] = 0.0
    return w, sigma
