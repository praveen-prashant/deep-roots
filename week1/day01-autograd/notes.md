# Day 01 — Tensors & Autograd Internals

**Date:** 2026-04-04
**Week:** 1
**Focus area:** PyTorch Fundamentals
**Planned hours:** 2.5 | **Actual hours:** 2.5

---

## Objective

Build a minimal scalar autograd engine from scratch — understanding how
PyTorch's backward pass actually works before ever calling `.backward()`
again blindly.

---

## What I Built / Did

- ✅ Implemented `Value` class with data + grad storage
- ✅ Implemented `+`, `*`, `**`, `tanh`, `relu`, `exp` with their backward passes
- ✅ Implemented `backward()` with topological sort
- ✅ Ran the demo: single neuron → gradients verified against expected values
- ✅ Built Neuron, Layer, MLP classes on top of Value — trained to convergence

**Files:** `micrograd_engine.py`, `test_engine.py`

---

## Key Concepts Learned

### The Computation Graph

Every time you do an operation on a `Value`, it silently builds a graph.
Each node is a number. Each edge says "this number was made from those numbers
using this operation." When you write `c = a + b`, Python isn't just adding —
it's also creating a node `c` that remembers its parents `a` and `b` and
the operation `+`.

This graph is called a **computation graph** or **DAG (directed acyclic graph)**.
PyTorch builds the exact same graph for tensors — you just don't see it.
Every `.grad_fn` on a tensor is a node in that graph.

```
a(2.0) ──┐
          ├──[*]── x1w1(-6.0) ──┐
w1(-3.0)──┘                     ├──[+]── n(0.88) ──[tanh]── o(0.71)
                                 │
x2(0.0) ──┐                     │
           ├──[*]── x2w2(0.0) ──┘
w2(1.0) ──┘
                     b(6.88) ───┘
```

### Reverse-Mode Autodiff (Backprop)

The question autograd answers is: "if I nudge this number up by a tiny amount,
how much does the final loss change?" That answer is the gradient.

Forward pass: compute the output (left to right in the graph above).
Backward pass: starting from the loss, flow gradients backwards (right to left).

At each node, the chain rule says:

```
dL/d(input) = dL/d(output) * d(output)/d(input)
               ^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^
               arrives here   local gradient
               (out.grad)     (we compute this per operation)
```

`dL/d(output)` arrives from the node ahead of us. We multiply it by the local
gradient of our specific operation. That gives us `dL/d(input)`, which we pass
backwards to our parent nodes. Every `_backward` function we wrote does exactly
this one step.

### Topological Sort

You can't run backward on a node until all nodes *after* it have already run
— because a node needs `out.grad` to be fully accumulated before it can
compute its own contribution.

Topological sort guarantees this ordering. We do a depth-first search:
dive all the way to the leaf nodes first, add them to the list on the way
back up. Then reverse the list → outputs come first, leaves come last.

```python
def build_topo(v):
    if v not in visited:
        visited.add(v)
        for child in v._prev:
            build_topo(child)   # go deep first
        topo.append(v)          # add AFTER children
```

Reversing gives: `[o, n, x1w1, x2w2, a, w1, x2, w2, b]` — exactly the
order we need to propagate gradients correctly.

### Why `+=` and not `=` in every backward

Each `_backward` uses `+=`:

```python
self.grad += other.data * out.grad
```

This is because the same `Value` can feed into multiple operations. If `a`
is used in two places, it receives gradient contributions from both paths.
`+=` accumulates them correctly. Using `=` would overwrite one path's
contribution with the other.

### Chain Rule in Code — One Concrete Example

For multiplication (`out = a * b`):
- Local gradient of `a` is `b` (derivative of `a*b` w.r.t. `a` = `b`)
- Local gradient of `b` is `a`
- So: `a.grad += b.data * out.grad` and `b.grad += a.data * out.grad`

For tanh (`out = tanh(n)`):
- Local gradient of `n` is `1 - tanh(n)²`
- So: `n.grad += (1 - t**2) * out.grad`

Every other backward is the same shape — just a different local gradient formula.

### zero_grad and Why It's Needed

Because backward uses `+=`, gradients accumulate across calls.
After each training step you must reset all `.grad` to zero:

```python
for p in model.parameters():
    p.grad = 0.0
```

Without this, step 2's gradient piles on top of step 1's, step 3 piles on
step 2's, and by step 10 you're updating with the sum of 10 steps — completely
wrong. PyTorch's `optimizer.zero_grad()` does exactly this reset.

**Exception — gradient accumulation:** sometimes you *intentionally* skip
`zero_grad` for N steps to simulate a larger batch than fits in memory.
After N steps you update once, then zero. The accumulated gradient is
mathematically identical to running the full batch at once.

---

## Code Snippet — The Complete Backward for `_mul`

```python
def _mul(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), '*')

    def _backward():
        self.grad  += other.data * out.grad   # d(a*b)/da = b
        other.grad += self.data  * out.grad   # d(a*b)/db = a

    out._backward = _backward
    return out
```

This is the full pattern every operation follows:
1. Compute output (forward)
2. Define `_backward` as a closure that has access to inputs and output
3. Attach it to the output node
4. Return the output

---

## Key Output From Running the Code

```
Forward pass:
  x1*w1 = -6.0000
  n     =  0.8814  (pre-activation)
  o     =  0.7071  (tanh output)

Gradients:
  do/dw1 = 1.0000   ✅
  do/dw2 = 0.0000   ✅
  do/dx1 = -1.5000  ✅

MLP training:
  step 00 | loss = 1.5100
  step 19 | loss = 0.0364  ← converged
```

---

## Surprises / Gotchas

- `_backward` is a **closure** — it captures `self`, `other`, and `out` by
  reference at the time it's defined. This is how it still has access to those
  values when called later during `backward()`.
- Leaf nodes (inputs like `x1`, `w1`) get their `grad` populated but their
  `_backward` does nothing — they have no parents to pass gradient to.
- The bias `b = 6.88...` in the demo is a specific value chosen so that
  `tanh(n) ≈ 0.707` — just makes the demo numbers clean.

---

## Deliverable ✅

> **Planned:** Working micrograd-style engine: Value class with +, *, tanh,
> backward, and topo sort
>
> **Actual:** Full engine with +, *, **, tanh, relu, exp + Neuron/Layer/MLP
> classes + gradcheck-ready test suite

---

## Questions for Later

- `p.grad = 0.0` vs `p.grad.zero_()` — why does in-place mutation matter for tensors but not Python floats? How does PyTorch track tensor identity internally?
- Dead neurons: if Kaiming init keeps pre-activations positive early, what happens later in training when weights drift negative? Is there a fix beyond init?
- PyTorch graph nodes represent whole operations not elements — how does `MmBackward0` know the shapes of its gradient outputs without storing the full input tensors?

---

## Resources Used

- [micrograd](https://github.com/karpathy/micrograd) — Karpathy's original
- [Karpathy's micrograd lecture](https://www.youtube.com/watch?v=VMj-3S1tku0)

---

## Tomorrow's Setup

Day 02 uses `torch.autograd.Function` — PyTorch's official API for custom
backward passes. The `_backward` closures we wrote today are the same idea,
just using PyTorch's infrastructure instead of our own.
