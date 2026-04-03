# Day 01 — Tensors & Autograd Internals

**Date:** 2026-04-04
**Week:** 1
**Focus area:** PyTorch Fundamentals
**Planned hours:** 2.5 | **Actual hours:** _fill in_

---

## Objective

Build a minimal scalar autograd engine from scratch — understanding how PyTorch's backward pass actually works before ever calling `.backward()` again blindly.

---

## What I Built / Did

- [ ] Implemented `Value` class with data + grad storage
- [ ] Implemented `+`, `*`, `**`, `tanh`, `exp`, `relu` with their backward passes
- [ ] Implemented `backward()` with topological sort
- [ ] Ran the demo: single neuron → loss → backward → verified gradients
- [ ] Verified gradients match PyTorch

**File:** `micrograd_engine.py`

---

## Key Concepts Learned

### Computation Graph

### Reverse-Mode Autodiff (Backprop)

### Topological Sort

### Chain Rule in Code

---

## Code Snippet (most important thing I wrote today)

```python
# paste the backward pass for one operation here
```

---

## Surprises / Mistakes / Gotchas

-

---

## Deliverable ✅ / ❌

> **Planned:** Working micrograd-style engine: Value class with +, *, tanh, backward, and topo sort
> **Actual:** _fill in_

---

## Questions for Later

-

---

## Resources Used

- [micrograd](https://github.com/karpathy/micrograd)
- [Karpathy's micrograd lecture](https://www.youtube.com/watch?v=VMj-3S1tku0)

---

## Tomorrow's Setup

Copy today's `Value` class into tomorrow's file — Day 02 builds directly on top of it.
