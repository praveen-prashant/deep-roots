# Day 02 — Custom Autograd Functions

**Date:** 2026-04-05
**Week:** 1
**Focus area:** PyTorch Fundamentals
**Planned hours:** 2.5 | **Actual hours:** _fill in_

---

## Objective

Use PyTorch's `torch.autograd.Function` to write custom forward+backward
passes that plug directly into PyTorch's autograd engine. Verify correctness
with `torch.autograd.gradcheck`.

## Connection to Day 01

Yesterday we built our own autograd engine (the `Value` class).
Today we use PyTorch's engine but write the rules for operations it doesn't
have — same idea, real infrastructure.

---

## What I Built / Did

- [ ] CustomReLU — forward + backward, gradcheck passing
- [ ] CustomSigmoid — forward + backward, gradcheck passing
- [ ] CustomLayerNorm — forward + backward, gradcheck passing
- [ ] Understood what `ctx` is and why `save_for_backward` exists
- [ ] Read the gradient checkpointing section and understood the tradeoff

**File:** `custom_functions.py`

---

## Key Concepts Learned

### torch.autograd.Function

### ctx and save_for_backward

### gradcheck

### Gradient Checkpointing

---

## Code Snippet (most important thing I wrote today)

```python
# paste your favourite backward() implementation here
```

---

## Surprises / Mistakes / Gotchas

-

---

## Deliverable ✅ / ❌

> **Planned:** 3 custom Function subclasses with passing gradcheck tests
> **Actual:** _fill in_

---

## Questions for Later

-

---

## Resources Used

- [PyTorch extending autograd](https://pytorch.org/docs/stable/notes/extending.html)
- [gradcheck docs](https://pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html)

---

## Tomorrow's Setup

Day 03 builds an MLP using only raw tensors — you'll lean on what you
understand about backward passes today.
