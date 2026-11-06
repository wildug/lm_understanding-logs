<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
H=6; hd=64
g0 = W['ln1_w.0']
print("ln1_w.0 sorted:", np.sort(g0)[::-1][:40])
print("n dims g0>0.5:", (g0>0.5).sum(), " g0<0.05:", (g0<0.05).sum(), " g0<0.1", (g0<0.1).sum())
print("ln1_b.0 big:", np.sort(np.abs(W['ln1_b.0']))[::-1][:10])
# layer 0 input subspace
Wq=W['W_q.0']*g0; Wk=W['W_k.0']*g0; Wv=W['W_v.0']*g0
# center (LN removes mean)
P = np.eye(384)-np.ones((384,384))/384
for name,M in [('q',Wq),('k',Wk),('v',Wv),('qkv',np.vstack([Wq,Wk,Wv]))]:
    s = np.linalg.svd(M@P, compute_uv=False)
    print(name, s[:40])
    print('  cum energy 28,60,100,150:', [float((s[:r]**2).sum()/(s**2).sum()) for r in (28,60,100,150)])
# per head sym fraction and eig trace
print("layer head symfrac  trace/nuc(QK)")
for l in range(4):
    g = W[f'ln1_w.{l}']
    for j in range(H):
        s = slice(j*hd,(j+1)*hd)
        QK = (W[f'W_q.{l}'][s]*g).T@(W[f'W_k.{l}'][s]*g)
        S = (QK+QK.T)/2
        sf = (S**2).sum()/ (QK**2).sum()
        tr = np.trace(QK)/np.linalg.svd(QK,compute_uv=False).sum()
        ev = np.linalg.eigvals(QK)
        print(l,j,"%.3f %.3f  eigRe+ %.2f  eigRe- %.2f"%(sf,tr,ev.real[ev.real>0].sum(), ev.real[ev.real<0].sum()))
```