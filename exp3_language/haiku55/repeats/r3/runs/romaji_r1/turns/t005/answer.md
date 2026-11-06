The QK top singular vectors in layers 1 to 3 all load on the same few dimensions, 21, 99, 58 and 39, which are the layer-0 scalar channel. I still haven't tested whether any head's output feeds later value or MLP inputs. I'll check that next, since previous-character information can reach the MLPs without going through keys.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
H, L = 6, 4
N = L * H
def lab(a): return f"L{a//H}H{a%H}"
def head(l, j):
    s = slice(64*j, 64*j+64)
    return dict(g=W[f'ln1_w.{l}'], Wv=W[f'W_v.{l}'][s], Wo=W[f'W_o.{l}'][:, s])
hs = [head(l, j) for l in range(L) for j in range(H)]
OVw = [(h['Wo'] @ h['Wv']) * h['g'][None, :] for h in hs]
def nf(A, B):
    return np.linalg.norm(A @ B) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12)

Vc = np.full((N, N), np.nan)
for a in range(N):
    for b in range(N):
        if b // H > a // H:
            hb = hs[b]
            Vc[a, b] = nf(hb['Wv'] * hb['g'][None, :], OVw[a])

Mc = np.full((N, L), np.nan)   # writer -> MLP input of layer m (reads after the same-layer attention)
for a in range(N):
    for m in range(a // H, L):
        R = W[f'W_fc.{m}'] * W[f'ln2_w.{m}'][None, :]
        Mc[a, m] = nf(R, OVw[a])

print("V-composition, L0 writers (cols = later heads):")
print("       " + " ".join(f"L{b//H}H{b%H}".rjust(5) for b in range(6, N)))
for a in range(6):
    print(lab(a).ljust(7), " ".join("   ." if np.isnan(Vc[a, b]) else f"{Vc[a, b]:5.2f}" for b in range(6, N)))

print("\nMLP-input composition (writer -> W_fc of layer m), per writer:")
for a in range(N):
    row = " ".join("   ." if np.isnan(Mc[a, m]) else f"{Mc[a, m]:5.2f}" for m in range(L))
    print(lab(a).ljust(7), row)

print("\nLargest V-composition per writer (reader, value):")
for a in range(N):
    if np.all(np.isnan(Vc[a])):
        continue
    b = np.nanargmax(Vc[a])
    print(lab(a).ljust(7), lab(b), f"{Vc[a, b]:.2f}")
```