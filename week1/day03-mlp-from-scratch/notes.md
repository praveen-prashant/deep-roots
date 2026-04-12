# Day 03 — MLP from Raw Tensors

**Date:** 2026-04-12
**Week:** 1
**Focus area:** PyTorch Fundamentals
**Planned hours:** 2.5 | **Actual hours:** 2.5

---

## Objective

Build a complete MLP training loop using only raw PyTorch tensors — no `nn.Module`, no `nn.Linear`, no `optim.Adam` — to understand exactly what those abstractions are doing.

---

## What I Built / Did

- [x] `LinearLayer` — weight + bias tensors with Kaiming init, forward `x @ W.T + b`
- [x] `MLP` — stacked LinearLayers with ReLU, `parameters()` list, `zero_grad()`
- [x] `Adam` — full optimiser from scratch: momentum (m), adaptive rate (v), bias correction, update
- [x] Training loop on 2D spiral dataset — reaches 96.7% accuracy in 1500 steps
- [x] 7 tests: shape checks, weight-match vs `nn.Linear`, grad flow, Adam 1-step match vs `torch.optim.Adam`, XOR convergence

**File:** `mlp.py`, `test_mlp.py`

---

## Key Concepts Learned

### The Four-Step Training Loop

Every PyTorch training loop — no matter how fancy — is always these four operations in order:

1. **Forward**: compute predictions and loss, which builds the computation graph
2. **`zero_grad()`**: clear accumulated gradients from the previous step (because backward uses `+=`)
3. **`backward()`**: chain rule flows from loss back to every `requires_grad` tensor
4. **`step()`**: use the gradients to update the parameters

`nn.Module`, `DataLoader`, learning rate schedulers, mixed precision — all of it wraps around this core loop. Knowing the loop cold means no abstraction is a black box.

### Parameters Are Just Tensors with `requires_grad=True`

`nn.Linear` is not magic. It's two tensors — a weight matrix `(out, in)` and a bias `(out,)` — with `requires_grad=True`. Calling `.requires_grad_(True)` is the only thing that makes PyTorch start tracking operations on that tensor. Once tracked, `loss.backward()` populates `.grad` automatically via the same mechanism built in Day 01, just running on tensors instead of scalars.

`nn.Module` adds a *parameter registry* — a way to collect all those tensors so you can iterate over them, call `zero_grad()` on all of them at once, and pass them to an optimiser. Day 03's `MLP.parameters()` returning a plain Python list is exactly that registry, unabstracted.

### W and b vs gamma and beta — Parameters Are Not All the Same

`LinearLayer` has two parameters: `W` (weight matrix) and `b` (bias). These are **different in kind** from LayerNorm's `gamma` and `beta`, even though all four are trained by the optimiser.

`W` is `(out_features, in_features)` — a matrix that **mixes** input features together via `x @ W.T`. This is where the network learns relationships between features. `b` is a per-output offset that shifts the output regardless of input.

`gamma` and `beta` (from Day 2's `CustomLayerNorm`) are `(features,)` vectors that **don't mix** — they scale and shift each feature independently after normalisation. They restore expressive power that the normalisation step removed.

In a transformer block this distinction is visible:
```
input
  → LayerNorm          (gamma, beta — stabilise)
  → MultiHeadAttention (W_q, W_k, W_v, W_o — compute)
  → LayerNorm          (gamma, beta — stabilise)
  → MLP                (W1, b1, W2, b2 — compute)
  → output
```

All are "parameters" in PyTorch's sense — `requires_grad=True`, updated by the optimiser. But `W` does the heavy lifting; `gamma`/`beta` do the housekeeping.

### Kaiming Initialisation

If you initialise weights from a standard normal (`std=1`), the variance of activations grows or shrinks with each layer depending on the fan-in. After 10 layers, you either get exploding or vanishing values before training even starts.

Kaiming (He) init scales the standard deviation by `sqrt(2 / fan_in)`. The factor of 2 compensates for ReLU zeroing out half the activations on average. Result: variance stays stable regardless of depth. For a layer with 64 inputs: `std = sqrt(2/64) ≈ 0.177`.

### Adam Optimiser

SGD applies the raw gradient directly: `θ -= lr * grad`. It's noisy and one learning rate fits all parameters.

Adam adds two running statistics per parameter:

**Momentum** (`m`): an exponentially-weighted average of past gradients. Noisy gradient steps cancel out; consistent directions accumulate. `m ← β1 * m + (1 - β1) * grad` (β1 = 0.9 means 90% past, 10% new).

**Adaptive rate** (`v`): an exponentially-weighted average of squared gradients. Parameters that historically receive large gradients get a smaller effective step; parameters with small gradients get a larger one. `v ← β2 * v + (1 - β2) * grad²`.

**Bias correction**: at step 1, both `m` and `v` are still close to zero (initialised as zero). Dividing by `(1 - β^t)` corrects for this cold-start bias so the first few steps aren't artificially small.

**Update**: `θ -= lr * (m / (1 - β1^t)) / (sqrt(v / (1 - β2^t)) + eps)`

---

## Code Snippet (most important thing I wrote today)

```python
def step(self):
    self.t += 1
    with torch.no_grad():
        for i, p in enumerate(self.params):
            g = p.grad
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g ** 2
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (v_hat.sqrt() + self.eps)
```

`torch.no_grad()` is needed here because parameter updates (`p -= ...`) must not be recorded by autograd — these are not part of the computation graph, they're in-place mutations of the parameters themselves.

---

## Surprises / Mistakes / Gotchas

- The parameter update must be wrapped in `torch.no_grad()`. Without it, PyTorch would try to track the update itself as part of the computation graph — leading to graph corruption or memory leaks on subsequent iterations.
- `lr=1e-3` (Adam's default) was too slow for 500 steps on the spiral. Needed `lr=1e-2` and 1500 steps to reach >95%. This is a good reminder that "Adam's default lr" is a starting point, not a fixed rule.
- `zero_grad()` must come *before* `backward()`, not after. Calling it after clears the gradients you just computed and you'd step with zeros.
- Saving the *output* (sigmoid) vs the *input* in `ctx.save_for_backward` (Day 02 lesson) has a parallel here: in Adam we save `m` and `v` between steps, not the gradients themselves — same principle of caching what's cheapest to use at update time.

---

## Deliverable ✅ / ❌

> **Planned:** MLP + Adam from scratch, trained to convergence
> **Actual:** LinearLayer + MLP + Adam all implemented from scratch. 7/7 tests passing including 1-step match against `torch.optim.Adam`. Spiral training reaches 96.7% accuracy at step 1499.

---

## Questions for Later

- How does `nn.Module`'s parameter registry actually work — is it just `__setattr__` intercepting tensor assignments?
- Adam has a weight decay variant (AdamW) that's standard in LLM training — what's the difference and why does it matter?
- Gradient accumulation: if you skip `zero_grad()` for N steps then step once, is the result mathematically identical to a batch N× larger?

---

## Resources Used

- [Adam paper — Kingma & Ba 2014](https://arxiv.org/abs/1412.6980)
- [Kaiming init — He et al. 2015](https://arxiv.org/abs/1502.01852)

---

## Tomorrow's Setup

Day 04 builds multi-head attention from scratch — re-read the MHA equations before starting so the shapes are familiar.
