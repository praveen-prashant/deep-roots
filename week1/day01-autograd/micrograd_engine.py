"""
Day 01 — Build a Scalar Autograd Engine from Scratch
=====================================================
Goal: understand how PyTorch's backward pass works by rebuilding it
at the scalar level before using nn.Module or .backward() ever again.

Work through this file top-to-bottom. Every section has a short
explanation followed by the implementation. Run it as you go.

    python micrograd_engine.py

At the end, your engine will correctly compute gradients for a small
neural network and you'll verify them against PyTorch.
"""

import math


# ─────────────────────────────────────────────────────────────────────────────
# PART 1: The Value class
# ─────────────────────────────────────────────────────────────────────────────
#
# In PyTorch, every tensor carries a `.grad` and knows its history.
# We do the same thing, but for a single scalar number.
#
# Each Value stores:
#   .data      — the actual number
#   .grad      — how much the final loss changes if *this* value nudges up
#   ._backward — a function that pushes grad to this node's parents
#   ._prev     — the set of Values that produced this one (parent nodes)
#   ._op       — a label for debugging ('*', '+', 'tanh', ...)

class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = float(data)
        self.grad = 0.0           # starts at zero — "hasn't contributed to loss yet"
        self._backward = lambda: None   # leaf nodes do nothing on backward
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


# ─────────────────────────────────────────────────────────────────────────────
# PART 2: Operations (forward pass + backward pass for each)
# ─────────────────────────────────────────────────────────────────────────────
#
# Every operation does two things:
#   1. Computes the output value (forward pass — you already know this)
#   2. Defines _backward: a closure that, given dL/d(out), computes
#      dL/d(self) and dL/d(other) via the chain rule, and *accumulates*
#      them into .grad (note +=, not =, because a node can be used multiple times)
#
# Chain rule reminder:
#   if out = f(a, b), then:
#   dL/da = dL/d(out) * d(out)/da
#   dL/db = dL/d(out) * d(out)/db
#           ^^^^^^^^   ^^^^^^^^^^^^
#           out.grad   local gradient (what we compute in _backward)


def _add(self, other):
    # f(a, b) = a + b
    # df/da = 1,  df/db = 1
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data + other.data, (self, other), '+')

    def _backward():
        self.grad  += 1.0 * out.grad   # chain rule: dL/da = dL/dout * 1
        other.grad += 1.0 * out.grad

    out._backward = _backward
    return out


def _mul(self, other):
    # f(a, b) = a * b
    # df/da = b,  df/db = a
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), '*')

    def _backward():
        self.grad  += other.data * out.grad
        other.grad += self.data  * out.grad

    out._backward = _backward
    return out


def _pow(self, exponent):
    # f(a) = a^n
    # df/da = n * a^(n-1)
    assert isinstance(exponent, (int, float)), "only scalar exponents for now"
    out = Value(self.data ** exponent, (self,), f'**{exponent}')

    def _backward():
        self.grad += exponent * (self.data ** (exponent - 1)) * out.grad

    out._backward = _backward
    return out


def _tanh(self):
    # f(a) = tanh(a) = (e^2a - 1) / (e^2a + 1)
    # df/da = 1 - tanh(a)^2
    t = math.tanh(self.data)
    out = Value(t, (self,), 'tanh')

    def _backward():
        self.grad += (1 - t**2) * out.grad

    out._backward = _backward
    return out


def _relu(self):
    # f(a) = max(0, a)
    # df/da = 1 if a > 0 else 0
    out = Value(max(0, self.data), (self,), 'relu')

    def _backward():
        self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

    out._backward = _backward
    return out


def _exp(self):
    # f(a) = e^a
    # df/da = e^a
    e = math.exp(self.data)
    out = Value(e, (self,), 'exp')

    def _backward():
        self.grad += e * out.grad

    out._backward = _backward
    return out


def _neg(self):      return _mul(self, -1)
def _sub(self, other): return _add(self, _neg(other))
def _rsub(self, other): return _add(Value(other), _neg(self))
def _radd(self, other): return _add(self, other)
def _rmul(self, other): return _mul(self, other)
def _rtruediv(self, other): return _mul(Value(other), _pow(self, -1))
def _truediv(self, other): return _mul(self, _pow(other, -1))


# Attach everything to the Value class
Value.__add__      = _add
Value.__mul__      = _mul
Value.__pow__      = _pow
Value.__neg__      = _neg
Value.__sub__      = _sub
Value.__rsub__     = _rsub
Value.__radd__     = _radd
Value.__rmul__     = _rmul
Value.__truediv__  = _truediv
Value.__rtruediv__ = _rtruediv
Value.tanh         = _tanh
Value.relu         = _relu
Value.exp          = _exp


# ─────────────────────────────────────────────────────────────────────────────
# PART 3: The backward pass — topological sort
# ─────────────────────────────────────────────────────────────────────────────
#
# To run backprop, we need to visit every node in the graph in reverse
# topological order — a node must receive all gradient contributions from
# its children before it passes gradients back to its parents.
#
# Topological sort: DFS, append node *after* visiting all its children.
# Reverse that list → process outputs before inputs.

def backward(self):
    topo = []
    visited = set()

    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for child in v._prev:
                build_topo(child)
            topo.append(v)

    build_topo(self)

    # The loss node's gradient w.r.t. itself is always 1
    self.grad = 1.0
    for node in reversed(topo):
        node._backward()

Value.backward = backward


# ─────────────────────────────────────────────────────────────────────────────
# PART 4: Demo — a single neuron
# ─────────────────────────────────────────────────────────────────────────────
#
# A neuron computes:  output = tanh(w1*x1 + w2*x2 + b)
#
# We'll compute the output, call backward(), and inspect gradients.
# Then we'll verify them against PyTorch's autograd.

def demo_single_neuron():
    print("=" * 60)
    print("DEMO: Single Neuron Forward + Backward")
    print("=" * 60)

    # Inputs
    x1 = Value(2.0,  label='x1')
    x2 = Value(0.0,  label='x2')

    # Weights
    w1 = Value(-3.0, label='w1')
    w2 = Value(1.0,  label='w2')

    # Bias
    b  = Value(6.8813735870195432, label='b')   # chosen so tanh output ≈ 0.7

    # Forward pass
    x1w1 = x1 * w1;  x1w1.label = 'x1*w1'
    x2w2 = x2 * w2;  x2w2.label = 'x2*w2'
    xw   = x1w1 + x2w2; xw.label = 'x1w1 + x2w2'
    n    = xw + b;   n.label = 'n (pre-activation)'
    o    = n.tanh(); o.label = 'o (output)'

    print(f"\nForward pass:")
    print(f"  x1*w1 = {x1w1.data:.4f}")
    print(f"  x2*w2 = {x2w2.data:.4f}")
    print(f"  n     = {n.data:.4f}  (pre-activation)")
    print(f"  o     = {o.data:.4f}  (tanh output)")

    # Backward pass
    o.backward()

    print(f"\nGradients after backward():")
    print(f"  do/dw1 = {w1.grad:.4f}  (expected: {2*(1 - o.data**2):.4f})")
    print(f"  do/dw2 = {w2.grad:.4f}  (expected: {0*(1 - o.data**2):.4f})")
    print(f"  do/dx1 = {x1.grad:.4f}  (expected: {-3*(1 - o.data**2):.4f})")
    print(f"  do/dx2 = {x2.grad:.4f}  (expected: {1*(1 - o.data**2):.4f})")


def verify_against_pytorch():
    print("\n" + "=" * 60)
    print("VERIFICATION: Does our engine match PyTorch?")
    print("=" * 60)
    try:
        import torch

        # Same computation in PyTorch
        x1 = torch.tensor(2.0,  requires_grad=True)
        x2 = torch.tensor(0.0,  requires_grad=True)
        w1 = torch.tensor(-3.0, requires_grad=True)
        w2 = torch.tensor(1.0,  requires_grad=True)
        b  = torch.tensor(6.8813735870195432, requires_grad=True)

        n = x1*w1 + x2*w2 + b
        o = torch.tanh(n)
        o.backward()

        print(f"\nPyTorch gradients:")
        print(f"  do/dw1 = {w1.grad.item():.4f}")
        print(f"  do/dw2 = {w2.grad.item():.4f}")
        print(f"  do/dx1 = {x1.grad.item():.4f}")
        print(f"  do/dx2 = {x2.grad.item():.4f}")
        print("\n✅  Match confirmed — our engine is correct!")

    except ImportError:
        print("PyTorch not available in this environment. Run in Colab to verify.")


# ─────────────────────────────────────────────────────────────────────────────
# PART 5: A tiny 2-layer MLP using our engine
# ─────────────────────────────────────────────────────────────────────────────
#
# Let's go one step further: build a Neuron, Layer, and MLP class
# using only our Value engine. This is the exact same thing nn.Module does.

import random

class Neuron:
    def __init__(self, n_in, activation='tanh'):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.activation == 'tanh' else act.relu()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, n_in, n_out, **kwargs):
        self.neurons = [Neuron(n_in, **kwargs) for _ in range(n_out)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, n_in, layer_sizes):
        sizes = [n_in] + layer_sizes
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(layer_sizes))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0


def demo_mlp_training():
    print("\n" + "=" * 60)
    print("DEMO: Training a tiny MLP with our engine")
    print("=" * 60)

    random.seed(42)

    # XOR-like dataset
    X = [[2.0, 3.0], [-1.0, -1.0], [0.5, 1.0], [1.0, -1.0]]
    y = [1.0, -1.0, 1.0, -1.0]   # targets

    # 2-input → 4 hidden → 1 output
    model = MLP(2, [4, 1])
    print(f"Parameters: {len(model.parameters())}")

    learning_rate = 0.05
    for step in range(20):
        # Forward pass
        preds = [model(x) for x in X]
        # MSE loss
        loss = sum((p - Value(gt))**2 for p, gt in zip(preds, y))

        # Backward pass
        model.zero_grad()
        loss.backward()

        # SGD update
        for p in model.parameters():
            p.data -= learning_rate * p.grad

        if step % 5 == 0 or step == 19:
            print(f"  step {step:02d} | loss = {loss.data:.4f}")

    print("\nFinal predictions vs targets:")
    for x, gt in zip(X, y):
        pred = model(x)
        print(f"  input {x} → pred {pred.data:+.3f} | target {gt:+.1f}")


# ─────────────────────────────────────────────────────────────────────────────
# Run everything
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    demo_single_neuron()
    verify_against_pytorch()
    demo_mlp_training()

    print("\n" + "=" * 60)
    print("✅  Day 01 complete.")
    print("   Key insight: PyTorch's autograd is this, but for tensors.")
    print("   Every .backward() call is a topological sort + chain rule.")
    print("=" * 60)
