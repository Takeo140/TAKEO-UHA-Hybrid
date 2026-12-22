import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from hybrid import HybridPhysicalAI, WINDOW
from physics import make_dataset

def test_predict_and_rollout_shapes():
    model = HybridPhysicalAI(device="cpu")
    data = make_dataset(5, 160, seed=999)
    window = data[:, :WINDOW]
    pred = model.predict(window)
    assert pred.shape == (5, 4)
    assert torch.isfinite(pred).all()
    roll = model.rollout(window, horizon=10)
    assert roll.shape == (5, 10, 4)
    assert torch.isfinite(roll).all()
    assert model.params == 614090
