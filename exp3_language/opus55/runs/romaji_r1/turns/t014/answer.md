```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
Wq3,Wk3,Wv3,Wo3=head(0,3); OV3=Wo3@Wv3
T=rowsp(Wv3,24)
Wq0,Wk0,Wv0,Wo0=head(0,0); OV0=Wo0@Wv0
rng=np.random.default_rng(0)
def stats(M):
    sym=(M+M.T)/2; es=np.linalg.eigvalsh(sym)
    return np.trace(M)/np.linalg.norm(M), es[-3:][::-1], es[:3]
print("trace/||M|| measures diagonal dominance in T coords (random ~ +-1)")
for L in range(1,4):
    for j in range(6):
        Wq,Wk,Wv,Wo=head(L,j); QK=Wq.T@Wk/8
        M1=T.T@QK@OV3@T     # query = current token, key = prev-token output (induction)
        M2=T.T@QK@T          # query token vs key token (same-token)
        M3=T.T@QK@OV0@T      # key = L0H0 output
        r1=stats(M1); r2=stats(M2); r3=stats(M3)
        print(f"L{L}H{j} induct(T x OV3 T): tr/|M| {r1[0]:5.2f} |M| {np.linalg.norm(M1):.3f} | same-tok: tr/|M| {r2[0]:5.2f} |M| {np.linalg.norm(M2):.3f} | T x OV0 T: tr/|M| {r3[0]:5.2f} |M| {np.linalg.norm(M3):.3f}")
```