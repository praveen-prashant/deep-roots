"""
Tests for Day 03 MLP from scratch.

Checks:
  - LinearLayer output shape and gradient flow
  - LinearLayer output matches nn.Linear with identical weights
  - MLP forward shapes are correct
  - Adam update matches torch.optim.Adam on a single step

Run:
    pytest test_mlp.py
    python test_mlp.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from mlp import LinearLayer, MLP, Adam


def check(label, passed):
    status = "✅" if passed else "❌"
    print(f"  {status}  {label}")
    return passed


# ─────────────────────────────────────────────────────────────────────────────

def test_linear_shape():
    print("\n── LinearLayer: output shape ──")
    layer = LinearLayer(4, 8)
    x = torch.randn(16, 4)
    out = layer(x)
    check("output shape (16, 8)", out.shape == (16, 8))


def test_linear_matches_nn():
    """Our LinearLayer should produce the same output as nn.Linear with the same weights."""
    print("\n── LinearLayer: matches nn.Linear ──")

    torch.manual_seed(0)
    layer = LinearLayer(8, 4)

    # Copy our weights into an nn.Linear
    ref = nn.Linear(8, 4)
    with torch.no_grad():
        ref.weight.copy_(layer.W)
        ref.bias.copy_(layer.b)

    x = torch.randn(5, 8)
    ours   = layer(x)
    theirs = ref(x)
    check("forward matches nn.Linear", torch.allclose(ours, theirs, atol=1e-6))


def test_linear_grad_flow():
    """Gradient must flow back to W and b."""
    print("\n── LinearLayer: gradient flow ──")
    layer = LinearLayer(4, 3)
    x = torch.randn(6, 4)
    loss = layer(x).sum()
    loss.backward()
    check("W.grad is not None", layer.W.grad is not None)
    check("b.grad is not None", layer.b.grad is not None)
    check("W.grad shape correct", layer.W.grad.shape == layer.W.shape)


def test_mlp_shape():
    print("\n── MLP: output shape ──")
    model = MLP([2, 16, 16, 3])
    x = torch.randn(10, 2)
    out = model(x)
    check("output shape (10, 3)", out.shape == (10, 3))


def test_mlp_parameter_count():
    print("\n── MLP: parameter count ──")
    # 2→16: 2*16 + 16 = 48
    # 16→16: 16*16 + 16 = 272
    # 16→3: 16*3 + 3 = 51
    # total: 48 + 272 + 51 = 371
    model = MLP([2, 16, 16, 3])
    n = sum(p.numel() for p in model.parameters())
    check(f"parameter count = 371 (got {n})", n == 371)


def test_adam_matches_pytorch():
    """Our Adam update should match torch.optim.Adam after one step."""
    print("\n── Adam: matches torch.optim.Adam ──")

    torch.manual_seed(0)
    W = torch.randn(4, 4, requires_grad=True)

    # Our Adam
    our_W = W.detach().clone().requires_grad_(True)
    our_adam = Adam([our_W], lr=1e-3)
    loss_ours = (our_W ** 2).sum()
    loss_ours.backward()
    our_adam.step()

    # PyTorch Adam
    pt_W = W.detach().clone().requires_grad_(True)
    pt_adam = optim.Adam([pt_W], lr=1e-3)
    loss_pt = (pt_W ** 2).sum()
    loss_pt.backward()
    pt_adam.step()

    check("W matches after 1 step", torch.allclose(our_W.detach(), pt_W.detach(), atol=1e-6))


def test_mlp_trains():
    """Loss should decrease over 200 steps on a trivial XOR-like dataset."""
    print("\n── MLP: loss decreases over training ──")

    torch.manual_seed(0)
    # 4-point XOR: (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→0
    X = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y = torch.tensor([0, 1, 1, 0])

    model = MLP([2, 16, 2])
    optimiser = Adam(model.parameters(), lr=1e-2)

    import torch.nn.functional as F
    losses = []
    for _ in range(200):
        logits = model(X)
        loss   = F.cross_entropy(logits, y)
        model.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())

    check("loss at step 200 < loss at step 0", losses[-1] < losses[0])
    check("final loss < 0.1", losses[-1] < 0.1)


if __name__ == '__main__':
    print("Running Day 03 MLP tests...")
    test_linear_shape()
    test_linear_matches_nn()
    test_linear_grad_flow()
    test_mlp_shape()
    test_mlp_parameter_count()
    test_adam_matches_pytorch()
    test_mlp_trains()
    print("\n── All tests complete ──")
