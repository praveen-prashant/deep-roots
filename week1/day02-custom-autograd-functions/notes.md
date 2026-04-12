# Day 02 — Custom Autograd Functions

**Date:** 2026-04-12
**Week:** 1
**Focus area:** PyTorch Fundamentals
**Planned hours:** 2.5 | **Actual hours:** 2.5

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

- [x] CustomReLU — forward + backward, gradcheck passing
- [x] CustomSigmoid — forward + backward, gradcheck passing
- [x] CustomLayerNorm — forward + backward, gradcheck passing (x, gamma, beta)
- [x] Understood what `ctx` is and why `save_for_backward` exists
- [x] Read the gradient checkpointing section and understood the tradeoff
- [x] `test_gradcheck_explanation` — manual finite-difference demo showing what gradcheck does internally

**File:** `custom_functions.py`

---

## Key Concepts Learned

### torch.autograd.Function

The pattern for any custom op: subclass `torch.autograd.Function`, implement `forward` and `backward` as `@staticmethod` methods, and invoke via `.apply()`. `forward` computes the output; `backward` receives the gradient of the loss w.r.t. the output (`grad_output`) and returns one gradient per forward input, applying the chain rule locally. The `@staticmethod` design means PyTorch calls these as pure functions — no object state, no `self`.

### ctx and save_for_backward

`ctx` is a context object that bridges `forward` and `backward`, which run at completely different points in time. You can't use a closure or instance variable because PyTorch manages when backward runs. `ctx.save_for_backward(*tensors)` is the correct way to pass tensors across — PyTorch tracks their lifetimes and frees them when no longer needed. Non-tensor state (like `N` in LayerNorm) can be stashed directly as `ctx.N = N`.

A subtlety: save what's cheapest for backward to use. For Sigmoid, saving the *output* `s` is better than saving the input `x`, because `sigmoid'(x) = s * (1 - s)` — no recomputation needed.

### gradcheck

`torch.autograd.gradcheck` verifies a backward implementation by comparing your analytical gradient against a numerical gradient computed via finite differences: `(f(x + eps) - f(x - eps)) / (2 * eps)`. If they match within tolerance, your backward is correct. Two requirements: inputs must be `float64` (float32 lacks the precision for finite differences to be reliable), and all inputs that receive gradients must have `requires_grad=True`. LayerNorm needs looser tolerances (`atol=1e-4`) because the backward involves more numerical operations.

### LayerNorm Parameters: gamma and beta

LayerNorm has two learnable parameters — `gamma` (scale) and `beta` (shift) — both vectors of size `(features,)`. They are **not** the same as a linear layer's `W` and `b`.

The distinction matters:

| | `W` / `b` (Linear) | `gamma` / `beta` (LayerNorm) |
|---|---|---|
| Shape | `W: (out, in)`, `b: (out,)` | Both `(features,)` |
| Operation | Matrix multiply — **mixes** features | Element-wise multiply/add — **no mixing** |
| Purpose | Transform representation | Restore scale/shift after normalisation |
| Init | Kaiming (W), zeros (b) | ones (gamma), zeros (beta) |

**Why normalise then rescale?** Normalisation (`x_hat = (x - mean) / std`) forces stable gradients during training. But it also destroys any scale the network learned. `gamma` and `beta` give the model freedom to undo the normalisation if that's optimal — so you get gradient stability without constraining expressive power.

**In a transformer**, both appear in sequence:
```
x → LayerNorm(gamma, beta) → Attention(W_q, W_k, W_v, W_o) → LayerNorm → MLP(W1, b1, W2, b2) → ...
```
Linear layers do the computation; LayerNorm stabilises the signal between them. All of `W`, `b`, `gamma`, `beta` are parameters updated by the optimiser — they just play different roles.

### Gradient Checkpointing

Normal training keeps all intermediate activations in memory during the forward pass so backward can use them — memory grows O(depth). `torch.utils.checkpoint.checkpoint` trades memory for compute: it discards activations during forward and recomputes them on-the-fly during backward. Result: ~sqrt(N) peak memory at the cost of ~33% more compute (one extra forward pass per checkpointed block). Used in Week 2 when pre-training GPT where memory is the bottleneck.

---

## Code Snippet (most important thing I wrote today)

```python
# CustomLayerNorm.backward — chain rule through mean and variance normalisation
@staticmethod
def backward(ctx, grad_output):
    x_hat, gamma, std = ctx.saved_tensors
    N = ctx.N

    dL_dbeta  = grad_output.sum(dim=tuple(range(grad_output.dim() - 1)))
    dL_dgamma = (grad_output * x_hat).sum(dim=tuple(range(grad_output.dim() - 1)))

    grad_scaled = grad_output * gamma          # dL/d(x_hat)
    dL_dx = (1.0 / (N * std)) * (
        N * grad_scaled
        - grad_scaled.sum(-1, keepdim=True)
        - x_hat * (grad_scaled * x_hat).sum(-1, keepdim=True)
    )
    return dL_dx, dL_dgamma, dL_dbeta
```

---

## Surprises / Mistakes / Gotchas

- `gradcheck` silently fails for float32 — the numerical gradient is too noisy at that precision, so matches look plausible but aren't trustworthy. Always use `float64`.
- `eps` in CustomLayerNorm is hardcoded in `forward`, not a function argument. This means `backward` only needs to return 3 gradients (for `x`, `gamma`, `beta`) — no gradient for `eps`. Passing `eps` as a forward argument would require returning a fourth `None` gradient.
- For LayerNorm backward, `gradcheck` needed slightly looser tolerances (`atol=1e-4`) compared to ReLU/Sigmoid because more chained operations accumulate floating-point error.
- The finite-difference demo in `test_gradcheck_explanation` is a good sanity check to internalize what gradcheck is actually doing before trusting it as a black box.

---

## Deliverable ✅ / ❌

> **Planned:** 3 custom Function subclasses with passing gradcheck tests
> **Actual:** All 3 implemented (CustomReLU, CustomSigmoid, CustomLayerNorm) with gradcheck passing for all inputs including gamma and beta. Bonus: manual finite-difference demo showing gradcheck internals.

---

## Questions for Later

- How does PyTorch's own LayerNorm backward differ from this implementation — does it use a fused CUDA kernel?
- When writing a Triton kernel (Day 09), do you still subclass `torch.autograd.Function` to define backward, or does Triton handle that differently?
- Gradient checkpointing recomputes activations — does it also rerun dropout with a different random mask, or does PyTorch handle that? *(answered in quiz: PyTorch saves/restores RNG state)*
- What exactly does `.apply()` do internally — how does it create and attach the `grad_fn` node to the output tensor?
- If `eps` is added as a forward argument but backward returns the wrong number of gradients, does PyTorch raise immediately or only on the backward call?

---

## Resources Used

- [PyTorch extending autograd](https://pytorch.org/docs/stable/notes/extending.html)
- [gradcheck docs](https://pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html)

---

## Tomorrow's Setup

Day 03 builds an MLP using only raw tensors — you'll lean on what you
understand about backward passes today.
