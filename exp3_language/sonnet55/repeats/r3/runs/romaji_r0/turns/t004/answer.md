<invoke name="x">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
H=6; hd=64
def sv(a): return np.linalg.svd(a, compute_uv=False)
def head_mats(l,j):
    sl=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][sl]*w1; Wk=W[f'W_k.{l}'][sl]*w1; Wv=W[f'W_v.{l}'][sl]*w1; Wo=W[f'W_o.{l}'][:,sl]
    return Wq,Wk,Wv,Wo
def cosm(a,b): return (a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b)
# ln1_w.0 distribution
w=W['ln1_w.0']; print("ln1_w.0 quantiles", np.quantile(w,[0,.1,.25,.5,.75,.9,1]), "n>0.5:",(w>0.5).sum(), "n<0.1:",(w<0.1).sum())
# L0H3, L0H0 spectra
for (l,j) in [(0,3),(0,0)]:
    Wq,Wk,Wv,Wo=head_mats(l,j); M=Wq.T@Wk/8
    print(f"L{l}H{j} QK sv first 30:", sv(M)[:30])
# similarity within layers
for l in range(4):
    Ms=[];OVs=[]
    for j in range(H):
        Wq,Wk,Wv,Wo=head_mats(l,j); Ms.append(Wq.T@Wk); OVs.append(Wo@Wv)
    C=np.array([[cosm(Ms[a],Ms[b]) for b in range(H)] for a in range(H)])
    D=np.array([[cosm(OVs[a],OVs[b]) for b in range(H)] for a in range(H)])
    print("layer",l,"QK cos\n",C,"\nOV cos\n",D)
```