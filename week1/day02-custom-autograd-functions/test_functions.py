"""
Gradient tests for Day 02 custom autograd functions.

torch.autograd.gradcheck works by:
  1. Computing your analytical gradient (via your backward())
  2. Computing a numerical gradient by slightly nudging each input
     and measuring how the output changes (finite differences)
  3. Checking they match within a tolerance

If gradcheck passes, your backward() is correct.

Important: gradcheck needs float64 (double precision) inputs —
float32 doesn't have enough precision for the finite difference
comparison to be reliable.

Run:
    python test_functions.py
"""

import torch
from custom_functions import CustomReLU, CustomSigmoid, CustomLayerNorm


def check(label, passed):
    status = "✅" if passed else "❌"
    print(f"  {status}  {label}")
    return passed


def test_relu():
    print("\n── CustomReLU ──")

    # gradcheck input must be float64 and require grad
    x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)

    passed = torch.autograd.gradcheck(CustomReLU.apply, (x,), eps=1e-6)
    check("gradcheck", passed)

    # Also verify forward matches PyTorch
    x_f = torch.randn(4, 6)
    ours   = CustomReLU.apply(x_f)
    theirs = torch.relu(x_f)
    check("forward matches torch.relu", torch.allclose(ours, theirs))


def test_sigmoid():
    print("\n── CustomSigmoid ──")

    x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)

    passed = torch.autograd.gradcheck(CustomSigmoid.apply, (x,), eps=1e-6)
    check("gradcheck", passed)

    x_f = torch.randn(4, 6)
    ours   = CustomSigmoid.apply(x_f)
    theirs = torch.sigmoid(x_f)
    check("forward matches torch.sigmoid", torch.allclose(ours, theirs))


def test_layernorm():
    print("\n── CustomLayerNorm ──")

    # gradcheck checks gradients w.r.t. ALL tensor inputs
    # so x, gamma, and beta all need requires_grad=True
    x     = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    gamma = torch.ones(8,    dtype=torch.float64, requires_grad=True)
    beta  = torch.zeros(8,   dtype=torch.float64, requires_grad=True)

    passed = torch.autograd.gradcheck(
        CustomLayerNorm.apply,
        (x, gamma, beta),
        eps=1e-5,
        atol=1e-4,   # LayerNorm backward is more sensitive, loosen tolerance slightly
    )
    check("gradcheck (x, gamma, beta)", passed)

    # Verify forward matches PyTorch
    x_f     = torch.randn(3, 8)
    gamma_f = torch.ones(8)
    beta_f  = torch.zeros(8)
    ours   = CustomLayerNorm.apply(x_f, gamma_f, beta_f)
    theirs = torch.nn.functional.layer_norm(x_f, [8], gamma_f, beta_f)
    check("forward matches F.layer_norm", torch.allclose(ours, theirs, atol=1e-6))


def test_gradcheck_explanation():
    """
    Show what gradcheck is actually doing under the hood.
    It nudges each input element by eps and measures the output change.
    That ratio (output_change / eps) is the numerical gradient.
    It compares this to your analytical gradient from backward().
    """
    print("\n── What gradcheck does (manual demo) ──")

    x   = torch.tensor([[1.0, -0.5]], dtype=torch.float64, requires_grad=True)
    eps = 1e-4

    # Analytical gradient via our backward
    out = CustomReLU.apply(x)
    out.sum().backward()
    analytical = x.grad.clone()

    # Numerical gradient via finite differences
    numerical = torch.zeros_like(x)
    for i in range(x.numel()):
        x_plus  = x.detach().clone(); x_plus.view(-1)[i]  += eps
        x_minus = x.detach().clone(); x_minus.view(-1)[i] -= eps
        f_plus  = CustomReLU.apply(x_plus).sum()
        f_minus = CustomReLU.apply(x_minus).sum()
        numerical.view(-1)[i] = (f_plus - f_minus) / (2 * eps)

    print(f"  Analytical gradient: {analytical.tolist()}")
    print(f"  Numerical gradient:  {numerical.tolist()}")
    match = torch.allclose(analytical, numerical, atol=1e-4)
    check("analytical ≈ numerical", match)


if __name__ == '__main__':
    print("Running Day 02 gradcheck tests...\n")
    test_relu()
    test_sigmoid()
    test_layernorm()
    test_gradcheck_explanation()
    print("\n── All tests complete ──")
