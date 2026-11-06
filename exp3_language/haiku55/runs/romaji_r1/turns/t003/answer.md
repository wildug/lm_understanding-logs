Composition shows L1 keys reading mainly from L0H5 (0.41–0.50), then L0H2 and L0H1. Layer-1 queries show almost no signal (≤0.11). The six L1 heads also share a common query direction (|cos| 0.5–0.67). A likely cause is the large constant LayerNorm bias ln1_b.1 (|b| ≈ 3, with entries up to 1.6), which adds a token-independent term to every query. I'll test that: how large the constant query/key parts are relative to the token-dependent parts, and how big the key-only score term is.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=170)
hd=64
print("rq = |Wq_j b| / |Wq_j diag(g)|_F (constant query part vs token part); rk likewise for keys")
print("keyonly_std = |diag(g) Wk_j^T Wq_j b|/8 : std of query-independent score term from the LN bias")
print("tokstd = |diag(g) QK_j diag(g)|_F/8 : std of token-token score term; ratio = keyonly/tokstd")
for l in range(4):
    g=np.asarray(W[f'ln1_w.{l}']); b=np.asarray(W[f'ln1_b.{l}'])
    Wq=np.asarray(W[f'W_q.{l}']); Wk=np.asarray(W[f'W_k.{l}'])
    print(f"layer {l}: |b|={np.linalg.norm(b):.2f} |g|={np.linalg.norm(g):.2f} |b|/|g|={np.linalg.norm(b)/np.linalg.norm(g):.2f}")
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Wqj=Wq[s]; Wkj=Wk[s]
        qb=Wqj@b; kb=Wkj@b
        Wqg=Wqj*g[None,:]; Wkg=Wkj*g[None,:]
        r_q=np.linalg.norm(qb)/np.linalg.norm(Wqg)
        r_k=np.linalg.norm(kb)/np.linalg.norm(Wkg)
        ko=np.linalg.norm(Wkg.T@qb)/8
        QKg=(Wqj.T@Wkj)*g[:,None]*g[None,:]
        tt=np.linalg.norm(QKg)/8
        print(f"L{l}H{j} rq={r_q:.2f} rk={r_k:.2f} keyonly_std={ko:.3f} tokstd={tt:.3f} ratio={ko/tt:.2f}")
```