"""The DDPM sampler of Experiment 2, rebuilt from its description (../../exp2_diffusion/networks/description.txt).

  - beta_t rises linearly from 0.0001 (t = 0) to 0.02 (t = 999); alpha_t = 1 - beta_t; abar_t = prod_{s <= t} alpha_s.
  - The network gets the noisy image (144 pixels) and the step t as 8 sines and 8 cosines, sin(t f_k), cos(t f_k),
    f_k = 1 / 10000^(k / 8), and predicts the clean image x0 (ReLU MLP, any number of hidden layers).
  - Generation: x_999 ~ N(0, I); at every step the prediction x0_hat, clipped to [-1, 1], gives the standard DDPM
    posterior step to t - 1: mean = c1 x0_hat + c2 x_t with c1 = sqrt(abar_{t-1}) beta_t / (1 - abar_t),
    c2 = sqrt(alpha_t) (1 - abar_{t-1}) / (1 - abar_t), plus sqrt(beta~_t) z with the posterior variance
    beta~_t = beta_t (1 - abar_{t-1}) / (1 - abar_t) (variance="posterior", the default) or beta_t ("beta").
    At t = 0 the step returns x0_hat itself (abar_{-1} = 1), so every sample lies in [-1, 1].

The noise comes from one numpy Generator (PCG64) seeded once per call: first x_999 (n x 144), then one n x 144 draw per
step from t = 999 down to t = 1. Every network sampled with the same seed meets exactly the same noise. Float64.

A network is a list of (W, b) pairs; an .npz holds W1, b1, W2, b2, ... (Experiment 2's format for two hidden layers).
"""
import numpy as np

T = 1000
BETAS = np.linspace(1e-4, 0.02, T, dtype=np.float64)
ALPHAS = 1.0 - BETAS
ABAR = np.cumprod(ALPHAS)
FREQ = 1.0 / 10000 ** (np.arange(8) / 8)


def load(path):
    z = np.load(path)
    n = sum(1 for k in z.files if k.startswith("W"))
    return [(z[f"W{i}"].astype(np.float64), z[f"b{i}"].astype(np.float64)) for i in range(1, n + 1)]


def save(layers, path):
    np.savez(path, **{f"{p}{i}": a.astype(np.float32) for i, (W, b) in enumerate(layers, 1)
                      for p, a in (("W", W), ("b", b))})


def time_embedding(t, n):
    e = np.concatenate([np.sin(t * FREQ), np.cos(t * FREQ)])
    return np.broadcast_to(e, (n, 16))


def predict_x0(layers, x, t):
    h = np.concatenate([x, time_embedding(t, len(x))], axis=1)
    for W, b in layers[:-1]:
        h = np.maximum(h @ W + b, 0.0)
    W, b = layers[-1]
    return h @ W + b


def sample(layers, n=1000, seed=0, variance="posterior", return_x0_track=False):
    rng = np.random.Generator(np.random.PCG64(seed))
    x = rng.standard_normal((n, 144))
    for t in range(T - 1, -1, -1):
        x0 = np.clip(predict_x0(layers, x, t), -1.0, 1.0)
        if t == 0:
            x = x0
            break
        ab, ab_prev, beta, alpha = ABAR[t], ABAR[t - 1], BETAS[t], ALPHAS[t]
        mean = (np.sqrt(ab_prev) * beta / (1 - ab)) * x0 + (np.sqrt(alpha) * (1 - ab_prev) / (1 - ab)) * x
        var = beta * (1 - ab_prev) / (1 - ab) if variance == "posterior" else beta
        x = mean + np.sqrt(var) * rng.standard_normal((n, 144))
    return x


def ascii_art(img):
    """One 12 x 12 image as text, two characters per pixel (the style of ../../exp2_diffusion/eval/samples/)."""
    chars = "  ..::--==++**##%%@@"
    lines = []
    for r in range(12):
        row = ""
        for c in range(12):
            v = (img[r * 12 + c] + 1) / 2
            k = int(np.clip(round(v * 9), 0, 9))
            row += chars[2 * k:2 * k + 2]
        lines.append(row)
    return "\n".join(lines)
