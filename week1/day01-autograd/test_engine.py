"""
Tests for Day 01 autograd engine.
Run with: python test_engine.py

Each test checks our engine against PyTorch — if they match, you're good.
"""

import math
from micrograd_engine import Value


def check(label, ours, pytorch_val, tol=1e-5):
    diff = abs(ours - pytorch_val)
    status = "✅" if diff < tol else "❌"
    print(f"  {status}  {label}: ours={ours:.6f}, pytorch={pytorch_val:.6f}, diff={diff:.2e}")
    return diff < tol


def test_basic_ops():
    print("\n── Basic operations ──")
    import torch

    a_v, b_v = Value(3.0), Value(-2.0)
    a_t = torch.tensor(3.0, requires_grad=True)
    b_t = torch.tensor(-2.0, requires_grad=True)

    # Addition
    out_v = a_v + b_v;  out_v.backward()
    out_t = a_t + b_t;  out_t.backward()
    check("add forward", out_v.data, out_t.item())
    check("add grad a",  a_v.grad,   a_t.grad.item())

    # Multiplication
    a_v, b_v = Value(3.0), Value(-2.0)
    a_t = torch.tensor(3.0, requires_grad=True)
    b_t = torch.tensor(-2.0, requires_grad=True)
    out_v = a_v * b_v;  out_v.backward()
    out_t = a_t * b_t;  out_t.backward()
    check("mul forward", out_v.data, out_t.item())
    check("mul grad a",  a_v.grad,   a_t.grad.item())
    check("mul grad b",  b_v.grad,   b_t.grad.item())

    # Power
    a_v = Value(3.0)
    a_t = torch.tensor(3.0, requires_grad=True)
    out_v = a_v ** 3;  out_v.backward()
    out_t = a_t ** 3;  out_t.backward()
    check("pow forward", out_v.data, out_t.item())
    check("pow grad",    a_v.grad,   a_t.grad.item())


def test_activations():
    print("\n── Activations ──")
    import torch

    for val in [-2.0, -0.5, 0.0, 0.5, 2.0]:
        # tanh
        v = Value(val); out = v.tanh(); out.backward()
        t = torch.tensor(val, requires_grad=True)
        tout = torch.tanh(t); tout.backward()
        check(f"tanh({val}) grad", v.grad, t.grad.item())

        # relu
        v = Value(val); out = v.relu(); out.backward()
        t = torch.tensor(val, requires_grad=True)
        tout = torch.relu(t); tout.backward()
        check(f"relu({val}) grad", v.grad, t.grad.item())


def test_chained_ops():
    print("\n── Chained operations (deeper graph) ──")
    import torch

    # Expression: out = tanh((a*b + c) ** 2) / a
    def compute_v(av, bv, cv):
        return ((av * bv + cv) ** 2).tanh() / av

    def compute_t(at, bt, ct):
        return torch.tanh((at * bt + ct) ** 2) / at

    a_v, b_v, c_v = Value(1.5), Value(-0.7), Value(0.3)
    a_t = torch.tensor(1.5, requires_grad=True)
    b_t = torch.tensor(-0.7, requires_grad=True)
    c_t = torch.tensor(0.3, requires_grad=True)

    out_v = compute_v(a_v, b_v, c_v); out_v.backward()
    out_t = compute_t(a_t, b_t, c_t); out_t.backward()

    check("chain forward", out_v.data, out_t.item())
    check("chain grad a",  a_v.grad,   a_t.grad.item())
    check("chain grad b",  b_v.grad,   b_t.grad.item())
    check("chain grad c",  c_v.grad,   c_t.grad.item())


def test_reuse(self=None):
    print("\n── Node reuse (a node used twice — grad must accumulate) ──")
    import torch

    # out = a * a + a   →  d(out)/da = 2a + 1
    a_v = Value(3.0)
    out_v = a_v * a_v + a_v
    out_v.backward()

    a_t = torch.tensor(3.0, requires_grad=True)
    out_t = a_t * a_t + a_t
    out_t.backward()

    check("reuse forward", out_v.data, out_t.item())
    check("reuse grad",    a_v.grad,   a_t.grad.item())  # expect 7.0


if __name__ == '__main__':
    print("Running Day 01 tests...\n")
    try:
        import torch
        test_basic_ops()
        test_activations()
        test_chained_ops()
        test_reuse()
        print("\n── All tests complete ──\n")
    except ImportError:
        print("PyTorch not found. Run in Colab to compare against PyTorch.")
        print("Without PyTorch, run the demos in micrograd_engine.py instead.")
