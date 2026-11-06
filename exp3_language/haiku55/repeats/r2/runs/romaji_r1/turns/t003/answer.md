Run 2 settles a few things. Layer-0 heads 1, 2, 4 and 5 share one output subspace concentrated in a few residual dimensions, and all layer-1 and layer-2 keys read the same input subspace (overlap 0.97–0.99). Layer-0 head 3 has the strongest rotational (positional) QK. Next I want to see which earlier heads and MLPs each later head reads through Q, K and V, including the MLP outputs, which run 2 did not include.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
H, hd, L, D = 6, 64, 4, 384
def Wq_h(l, j): return W[f'W_q.{l}'][j*hd:(j+1)*hd]
def Wk_h(l, j): return W[f'W_k.{l}'][j*hd:(j+1)*hd]
def Wv_h(l, j): return W[f'W_v.{l}'][j*hd:(j+1)*hd]
def Wo_h(l, j): return W[f'W_o.{l}'][:, j*hd:(j+1)*hd]
sq = np.sqrt(D)

def comp(R, Wsrc):
    # R: (k, 384) reads the residual; Wsrc: (384, m) writes into the residual; 1.0 = random baseline
    return np.linalg.norm(R @ Wsrc) / (np.linalg.norm(R) * np.linalg.norm(Wsrc)) * sq

def sources_before_attn(l):
    # everything written to the residual before layer l's attention
    S = []
    for m in range(l):
        for a in range(H):
            S.append((f"H{m}.{a}", Wo_h(m, a)))
        S.append((f"M{m}", W[f'W_proj.{m}']))
    return S

print("== attention reads (Q,K,V) of layers 1..3: top-5 sources; then scores of L0H0 and L0H3")
for lb in range(1, L):
    S = sources_before_attn(lb)
    for b in range(H):
        for nm, R in [('Q', Wq_h(lb, b)), ('K', Wk_h(lb, b)), ('V', Wv_h(lb, b))]:
            sc = sorted([(comp(R, Wsrc), name) for name, Wsrc in S], reverse=True)
            print(f"L{lb}H{b} {nm}: " + " ".join(f"{n}:{s:.2f}" for s, n in sc[:5]) +
                  f" | H0.0 {comp(R, Wo_h(0, 0)):.2f} H0.3 {comp(R, Wo_h(0, 3)):.2f}")

print("== MLP input reads (W_fc) of each layer: top-6 sources (heads of same layer, MLPs of earlier layers)")
for m in range(L):
    S = sources_before_attn(m) + [(f"H{m}.{a}", Wo_h(m, a)) for a in range(H)]
    R = W[f'W_fc.{m}']
    sc = sorted([(comp(R, Wsrc), name) for name, Wsrc in S], reverse=True)
    print(f"MLP{m} W_fc: " + " ".join(f"{n}:{s:.2f}" for s, n in sc[:6]))
```