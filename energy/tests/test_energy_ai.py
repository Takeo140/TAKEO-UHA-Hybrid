import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import torch
from model import DCEPhysical, DCEGenerative, TransformerBaseline, count_params

def test_physical_shape():
    m = DCEPhysical()
    assert m(torch.randn(2, 16, 4)).shape == (2, 4)

def test_generative_shape():
    m = DCEGenerative(81)
    assert m(torch.randint(81, (2, 64))).shape == (2, 64, 81)

def test_recurrent_step_matches_convolution():
    # Single layer, no norm difference: step state after L steps must equal
    # the convolution output before out_proj; check via layer internals.
    from model import DiscreteComplexLayer
    layer = DiscreteComplexLayer(128, 64).eval()
    x = torch.randn(1, 8, 128)
    with torch.no_grad():
        u = layer.in_proj(x)
        u = torch.complex(u[..., :64], u[..., 64:])
        h = torch.zeros(1, 64, dtype=torch.complex64)
        for t in range(8):
            h = layer._a() * h + u[:, t]
        a = layer._a()
        kernel = a.unsqueeze(1) ** torch.arange(8).unsqueeze(0)
        n = 16
        y = torch.fft.ifft(torch.fft.fft(u.transpose(1,2), n=n) *
                           torch.fft.fft(kernel, n=n).unsqueeze(0), n=n)[..., :8]
    assert torch.allclose(h, y[0, :, -1], atol=1e-4)

def test_energy_advantage():
    dce = DCEGenerative(81, layers=3, d_complex=96); tr = TransformerBaseline(vocab=81)
    assert dce.macs_per_token() * 4 < tr.macs_per_token(64)
    assert count_params(dce) * 3 < count_params(tr)

def test_discrete_phases():
    from model import DiscreteComplexLayer, quantize_phase, PHASES
    import math
    theta = torch.randn(64)
    q = quantize_phase(theta)
    steps = q / (2 * math.pi / PHASES)
    assert torch.allclose(steps, torch.round(steps), atol=1e-5)
