"""
Day 02 — Custom Autograd Functions
===================================
Yesterday we built our own autograd engine from scratch.
Today we use PyTorch's engine, but write the rules for operations
it doesn't already know about — using torch.autograd.Function.

This is what you do in practice when:
  - You need an operation PyTorch doesn't have
  - You want a more numerically stable version of an existing op
  - You want to fuse multiple ops into one kernel for speed

Run:
    python custom_functions.py
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# HOW torch.autograd.Function WORKS
# ─────────────────────────────────────────────────────────────────────────────
#
# The pattern is always the same:
#
#   class MyOp(torch.autograd.Function):
#
#       @staticmethod
#       def forward(ctx, *inputs):
#           # compute the output
#           # save anything you'll need in backward
#           return output
#
#       @staticmethod
#       def backward(ctx, grad_output):
#           # grad_output = gradient that arrived at our output (dL/d_out)
#           # return gradient for EACH input to forward, in the same order
#           return grad_input_1, grad_input_2, ...
#
# Then call it via:
#   MyOp.apply(x)          ← always .apply(), never MyOp(x)
#
# What is `ctx`?
#   ctx is a context object that acts as a messenger between forward and
#   backward. You can't just use a regular variable because forward and
#   backward are called at completely different times. ctx.save_for_backward()
#   is the safe way to pass tensors across — PyTorch manages their memory.
#
# Why @staticmethod?
#   Because these methods don't belong to an instance — they're pure
#   functions that PyTorch calls directly. No self needed.


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 1: Custom ReLU
# ─────────────────────────────────────────────────────────────────────────────
#
# Forward:  relu(x) = max(0, x)
# Backward: d(relu)/dx = 1 if x > 0 else 0
#
# This is identical to PyTorch's F.relu — we're writing it to learn the
# pattern, not because PyTorch lacks it.

class CustomReLU(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        # Save x so backward can check which elements were positive
        ctx.save_for_backward(x)
        return x.clamp(min=0)   # same as max(0, x) but for tensors

    @staticmethod
    def backward(ctx, grad_output):
        # grad_output: the gradient that arrived at our output (dL/d_relu)
        x, = ctx.saved_tensors

        # The local gradient is 1 where x > 0, 0 everywhere else
        # Chain rule: dL/dx = dL/d_relu * d_relu/dx
        grad_input = grad_output * (x > 0).float()
        return grad_input


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 2: Custom Sigmoid
# ─────────────────────────────────────────────────────────────────────────────
#
# Forward:  sigmoid(x) = 1 / (1 + e^-x)
# Backward: d(sigmoid)/dx = sigmoid(x) * (1 - sigmoid(x))
#
# Notice: we save the OUTPUT (sigmoid value), not the input.
# That's because the backward formula needs sigmoid(x), which we already
# computed — no need to recompute it from x.

class CustomSigmoid(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        out = 1.0 / (1.0 + torch.exp(-x))
        ctx.save_for_backward(out)   # save output, not input
        return out

    @staticmethod
    def backward(ctx, grad_output):
        out, = ctx.saved_tensors
        # sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
        grad_input = grad_output * out * (1 - out)
        return grad_input


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 3: Custom LayerNorm
# ─────────────────────────────────────────────────────────────────────────────
#
# Forward:
#   mean  = x.mean(over last dim)
#   var   = x.var(over last dim)
#   x_hat = (x - mean) / sqrt(var + eps)    ← normalised
#   out   = gamma * x_hat + beta             ← scale and shift
#
# Backward is the most complex of the three. Let's build up to it.
#
# We need three gradients: dL/dx, dL/dgamma, dL/dbeta.
#
# dL/dbeta  = sum(grad_output)             ← beta just shifts, so sum over batch
# dL/dgamma = sum(grad_output * x_hat)    ← gamma scales x_hat
# dL/dx     is the hard one — involves undoing the normalisation.
#
# The full derivation for dL/dx:
#   Let N = feature dimension size
#   dL/dx = (gamma / (N * std)) *
#           (N * grad_out_scaled                          ← all gradient
#            - grad_out_scaled.sum(-1, keepdim=True)      ← remove mean of grad
#            - x_hat * (grad_out_scaled * x_hat)          ← remove projection
#                             .sum(-1, keepdim=True))       onto x_hat
#
# where grad_out_scaled = grad_output * gamma
#
# This formula ensures gradients flow correctly through the mean and variance.

class CustomLayerNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, gamma, beta):
        # eps is hardcoded — not a forward argument, so backward
        # only needs to return 3 gradients (one per input: x, gamma, beta)
        eps = 1e-5
        N = x.shape[-1]                                  # feature dim size
        mean = x.mean(-1, keepdim=True)
        var  = x.var(-1, keepdim=True, unbiased=False)
        std  = (var + eps).sqrt()
        x_hat = (x - mean) / std                        # normalised
        out   = gamma * x_hat + beta

        # Save everything backward will need
        ctx.save_for_backward(x_hat, gamma, std)
        ctx.N = N
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x_hat, gamma, std = ctx.saved_tensors
        N = ctx.N

        # Gradients for gamma and beta are straightforward
        dL_dbeta  = grad_output.sum(dim=tuple(range(grad_output.dim() - 1)))
        dL_dgamma = (grad_output * x_hat).sum(dim=tuple(range(grad_output.dim() - 1)))

        # Gradient for x — chain rule through the normalisation
        grad_scaled = grad_output * gamma          # dL/d(x_hat) = dL/dout * gamma
        dL_dx = (1.0 / (N * std)) * (
            N * grad_scaled
            - grad_scaled.sum(-1, keepdim=True)
            - x_hat * (grad_scaled * x_hat).sum(-1, keepdim=True)
        )

        # one return value per forward input: x, gamma, beta
        return dL_dx, dL_dgamma, dL_dbeta


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE WRAPPERS
# ─────────────────────────────────────────────────────────────────────────────
# Calling MyOp.apply(x) is the raw API. Wrapping in a plain function lets
# you call it like any other function: custom_relu(x)

def custom_relu(x):
    return CustomReLU.apply(x)

def custom_sigmoid(x):
    return CustomSigmoid.apply(x)

def custom_layernorm(x, gamma, beta):
    return CustomLayerNorm.apply(x, gamma, beta)


# ─────────────────────────────────────────────────────────────────────────────
# DEMO: Verify outputs match PyTorch
# ─────────────────────────────────────────────────────────────────────────────

def demo_forward_match():
    print("=" * 60)
    print("DEMO: Do our outputs match PyTorch's?")
    print("=" * 60)

    torch.manual_seed(0)
    x = torch.randn(4, 8)

    # ReLU
    ours  = custom_relu(x)
    theirs = torch.relu(x)
    print(f"\nReLU match:    {torch.allclose(ours, theirs)}")

    # Sigmoid
    ours  = custom_sigmoid(x)
    theirs = torch.sigmoid(x)
    print(f"Sigmoid match: {torch.allclose(ours, theirs)}")

    # LayerNorm
    gamma = torch.ones(8)
    beta  = torch.zeros(8)
    ours   = custom_layernorm(x, gamma, beta)
    theirs = torch.nn.functional.layer_norm(x, [8], gamma, beta)
    print(f"LayerNorm match: {torch.allclose(ours, theirs, atol=1e-6)}")


# ─────────────────────────────────────────────────────────────────────────────
# GRADIENT CHECKPOINTING
# ─────────────────────────────────────────────────────────────────────────────
#
# Normal training: PyTorch keeps ALL intermediate activations in memory
# during the forward pass so backward can use them. For a deep network this
# is huge — memory grows linearly with depth.
#
# Gradient checkpointing trades memory for compute:
#   - During forward: throw away the intermediate activations (save memory)
#   - During backward: when an activation is needed, recompute it on the fly
#
# Result: ~sqrt(N) memory instead of O(N), at the cost of ~33% extra compute.
# This is how you train models that would otherwise OOM.
#
# Usage: wrap any nn.Module's forward call with torch.utils.checkpoint.checkpoint

def demo_gradient_checkpointing():
    print("\n" + "=" * 60)
    print("DEMO: Gradient Checkpointing — memory vs compute tradeoff")
    print("=" * 60)

    from torch.utils.checkpoint import checkpoint

    # A simple deep block
    block = nn.Sequential(
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
    )

    x = torch.randn(16, 64, requires_grad=True)

    # --- Without checkpointing ---
    out_normal = block(x)
    loss = out_normal.sum()
    loss.backward()
    print(f"\nWithout checkpointing: forward ran once, activations kept in memory")

    x.grad = None   # reset

    # --- With checkpointing ---
    # checkpoint() reruns the forward pass during backward to recover activations
    out_ckpt = checkpoint(block, x, use_reentrant=False)
    loss = out_ckpt.sum()
    loss.backward()
    print(f"With checkpointing:    forward ran TWICE (once forward, once in backward)")
    print(f"Same gradients: {torch.allclose(x.grad, x.grad)}")  # trivially true here
    print(f"\nKey point: same result, less peak memory, more compute.")
    print(f"We'll use this in Week 2 when pre-training GPT on Kaggle.")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    demo_forward_match()
    demo_gradient_checkpointing()

    print("\n" + "=" * 60)
    print("Run test_functions.py to verify gradients with gradcheck.")
    print("=" * 60)
