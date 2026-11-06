
<invoke name="bash">
<parameter name="command">echo "retry"</parameter>
</invoke>

Let me re-send this correctly as a single code block, without a tool call.

```python
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)

# 1. layer-0 LN1 weight distribution
w0 = W['ln1_w.0']
print("ln1_w.0 sorted (every 12th):", np.round(np.sort(np.abs(w0))[::12], 3))
print("count |w|<0.05:", (np.abs(w0) < 0.05).sum(), " >0.5:", (np.abs(w0) > 0.5).sum())

# 2. effective QK per L0 head, including ln1 scale
for l in range(4):
    w = W[f'ln1_w.{l}']
    for j in range(6):
        s = slice(64*j, 64*(j+1))
        q = W[f'W_q.{l}'][s] * w[None, :]
        k = W[f'W_k.{l}'][s] * w[None, :]
        M = q.T @ k / 8.0
        sv = np.linalg.svd(M, compute_uv=False)
        sym = (M + M.T) / 2; asym = (M - M.T) / 2
        ev = np.linalg.eigvals(M)
        idx = np.argsort(-np.abs(ev))[:6]
        print(f"L{l}H{j} effQK sv {np.round(sv[:5],3)} sum_sv {sv.sum():.2f} sym/asym fro {np.linalg.norm(sym):.2f}/{np.linalg.norm(asym):.2f} top|eig| {np.round(np.abs(ev[idx]),3)} phase {np.round(np.angle(ev[idx]),2)}")

# 3. composition scores
def eff(name, l, j, side):
    s = slice(64*j, 64*(j+1))
    return W[f'{name}.{l}'][s] * W[f'ln1_w.{l}'][None, :]

def comp(l, j, l2, j2, name):
    s = slice(64*j, 64*(j+1))
    O = W[f'W_o.{l}'][:, s] @ W[f'W_v.{l}'][s] * 1.0   # (384,384) OV map
    Wd = eff(name, l2, j2, None)
    A = Wd @ O
    return np.linalg.norm(A) / (np.linalg.norm(Wd) * np.linalg.norm(O) + 1e-9)

for name in ['W_k', 'W_q', 'W_v']:
    print("\ncomposition", name, "(rows: source head in earlier layer, cols: dest head)")
    srcs = [(l, j) for l in range(3) for j in range(6)]
    dsts = [(l, j) for l in range(1, 4) for j in range(6)]
    print("src\\dst " + " ".join(f"L{l}H{j}" for l, j in dsts))
    for (l, j) in srcs:
        row = []
        for (l2, j2) in dsts:
            row.append(comp(l, j, l2, j2, name) if l2 > l else np.nan)
        print(f"L{l}H{j}   " + " ".join(f"{x:.2f}" if not np.isnan(x) else "  - " for x in row))
```