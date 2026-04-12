"""
Day 03 — MLP from Raw Tensors
==============================
Days 01-02 taught us how autograd works under the hood.
Today we use PyTorch's autograd for real — but we build everything
else from scratch: the weight tensors, the forward pass, the update
rule, and the Adam optimiser.

No nn.Module. No nn.Linear. No optim.Adam.
Just tensors, .backward(), and manual parameter updates.

Run:
    python mlp.py
"""

import torch
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# PART 1: A single Linear layer from scratch
# ─────────────────────────────────────────────────────────────────────────────
#
# nn.Linear(in, out) does: y = x @ W.T + b
#
# Under the hood it's just:
#   W  — a (out, in) tensor, initialised with Kaiming uniform
#   b  — a (out,) tensor, initialised to zero
#
# We do the same thing manually.

class LinearLayer:
    """A single affine transformation: y = x @ W.T + b"""

    def __init__(self, in_features: int, out_features: int):
        # Kaiming uniform initialisation — keeps variance stable through ReLU layers.
        # std = sqrt(2 / fan_in)  →  range ±sqrt(6 / fan_in)
        std = (2.0 / in_features) ** 0.5
        self.W = torch.randn(out_features, in_features) * std
        self.b = torch.zeros(out_features)

        # Mark as trainable so we can collect them in parameters()
        self.W.requires_grad_(True)
        self.b.requires_grad_(True)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, in_features)
        # W: (out_features, in_features)
        # out: (batch, out_features)
        return x @ self.W.t() + self.b

    def parameters(self):
        return [self.W, self.b]


# ─────────────────────────────────────────────────────────────────────────────
# PART 2: MLP — stack of Linear + ReLU layers
# ─────────────────────────────────────────────────────────────────────────────
#
# Architecture: input → [Linear → ReLU] × (depth-1) → Linear → output
# The last layer has no activation — we'll apply cross-entropy loss externally.

class MLP:
    """Multi-layer perceptron built from raw tensors."""

    def __init__(self, layer_sizes: list[int]):
        # layer_sizes = [input_dim, hidden1, hidden2, ..., output_dim]
        self.layers = [
            LinearLayer(layer_sizes[i], layer_sizes[i + 1])
            for i in range(len(layer_sizes) - 1)
        ]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            # Apply ReLU after every layer except the last
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def zero_grad(self):
        for p in self.parameters():
            if p.grad is not None:
                p.grad.zero_()


# ─────────────────────────────────────────────────────────────────────────────
# PART 3: Adam optimiser from scratch
# ─────────────────────────────────────────────────────────────────────────────
#
# SGD: θ ← θ - lr * grad
#
# Adam improves on SGD in two ways:
#   1. Momentum (m): tracks an exponentially-weighted average of gradients.
#      This smooths out noisy gradients and accelerates learning in consistent
#      directions.  m ← β1 * m + (1 - β1) * grad
#
#   2. RMSProp (v): tracks an exponentially-weighted average of squared
#      gradients. This adapts the learning rate per parameter — large gradients
#      get a smaller effective lr, small gradients get a larger one.
#      v ← β2 * v + (1 - β2) * grad²
#
# Bias correction: at the start, m and v are initialised to zero and are
# biased towards zero. We correct by dividing by (1 - β^t).
#
# Update rule:
#   m_hat = m / (1 - β1^t)
#   v_hat = v / (1 - β2^t)
#   θ ← θ - lr * m_hat / (sqrt(v_hat) + eps)
#
# Typical hyperparameters (from the paper): lr=1e-3, β1=0.9, β2=0.999, eps=1e-8

class Adam:

    def __init__(self, params: list, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.lr     = lr
        self.beta1  = beta1
        self.beta2  = beta2
        self.eps    = eps
        self.t      = 0  # step counter for bias correction

        # First and second moment estimates, one per parameter
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]

    def step(self):
        self.t += 1
        with torch.no_grad():
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue

                g = p.grad

                # Update biased first and second moment estimates
                self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
                self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g ** 2

                # Bias correction
                m_hat = self.m[i] / (1 - self.beta1 ** self.t)
                v_hat = self.v[i] / (1 - self.beta2 ** self.t)

                # Parameter update
                p -= self.lr * m_hat / (v_hat.sqrt() + self.eps)


# ─────────────────────────────────────────────────────────────────────────────
# PART 4: Training on a toy dataset
# ─────────────────────────────────────────────────────────────────────────────
#
# We'll train a small MLP to classify points in a 2D spiral dataset —
# a classic non-linearly-separable problem that forces the MLP to learn curves.

def make_spiral(n_points=300, n_classes=3, noise=0.15):
    """Generate a 2D spiral dataset with n_classes arms."""
    X, y = [], []
    for c in range(n_classes):
        t = torch.linspace(0, 1, n_points // n_classes)
        angle = t * 4 * 3.14159 + (2 * 3.14159 * c / n_classes)
        r = t
        xi = r * torch.cos(angle) + noise * torch.randn_like(t)
        yi = r * torch.sin(angle) + noise * torch.randn_like(t)
        X.append(torch.stack([xi, yi], dim=1))
        y.append(torch.full((n_points // n_classes,), c, dtype=torch.long))
    return torch.cat(X), torch.cat(y)


def train():
    torch.manual_seed(42)

    X, y = make_spiral()          # (300, 2) features, (300,) labels

    # Architecture: 2 → 64 → 64 → 3
    model = MLP([2, 64, 64, 3])
    optimiser = Adam(model.parameters(), lr=1e-2)

    print("Training MLP on 2D spiral (2→64→64→3, Adam, 1500 steps)")
    print("-" * 55)

    for step in range(1500):
        # Forward pass
        logits = model(X)                           # (300, 3)
        loss   = F.cross_entropy(logits, y)

        # Backward pass
        model.zero_grad()
        loss.backward()

        # Update
        optimiser.step()

        if step % 100 == 0 or step == 1499:
            with torch.no_grad():
                preds    = logits.argmax(dim=1)
                accuracy = (preds == y).float().mean().item()
            print(f"  step {step:03d} | loss = {loss.item():.4f} | acc = {accuracy:.1%}")

    print("\nDone. A well-trained run should reach >95% accuracy.")


if __name__ == '__main__':
    train()
