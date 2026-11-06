<invoke name="x">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
H=6; hd=64
def head_mats(l,j):
    sl=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][sl]*w1; Wk=W[f'W_k.{l}'][sl]*w1; Wv=W[f'W_v.{l}'][sl]*w1; Wo=W[f'W_o.{l}'][:,sl]
    return Wq,Wk,Wv,Wo
# eigen-structure of QK forms (restricted to 64-dim: use Wq Wk^T (64x64) nonzero eigvals equal to those of M)
for l in range(4):
    for j in range(H):
        Wq,Wk,Wv,Wo=head_mats(l,j); N=(Wq@Wk.T)/8   # 64x64, same nonzero eigs as M
        ev=np.linalg.eigvals(N)
        order=np.argsort(-np.abs(ev))
        top=ev[order[:6]]
        pos=ev.real[ev.real>0].sum(); neg=-ev.real[ev.real<0].sum()
        imag_frac=np.sum(np.abs(ev.imag))/np.sum(np.abs(ev))
        print(f"L{l}H{j} trace {np.trace(N):.3f} sum|ev| {np.sum(np.abs(ev)):.2f} pos/neg {pos:.2f}/{neg:.2f} imagfrac {imag_frac:.2f} top ev:",np.round(top,2))
# logit subspace guess: spectrum of final-layer writes
Wo3=W['W_o.3']; Wp3=W['W_proj.3']
s=np.linalg.svd(np.hstack([Wo3,Wp3]),compute_uv=False); print("sv of [Wo3|Wproj3] first 40",s[:40]); print("every 20",s[::20])
s=np.linalg.svd(Wp3,compute_uv=False); print("sv Wproj3 first 40",s[:40])
for l in range(4):
    s=np.linalg.svd(np.hstack([W[f'W_o.{l}'],W[f'W_proj.{l}']]),compute_uv=False); print(l,"writes sv",s[[0,1,2,3,5,10,20,30,40,60,100,200]])
```