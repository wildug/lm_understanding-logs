
<invoke name="x">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
H=6; hd=64
def sv(a): return np.linalg.svd(a, compute_uv=False)
def effrank(s):
    p=s**2/np.sum(s**2); return np.exp(-np.sum(p*np.log(p+1e-30)))
# stacked layer-0 input space
for l in range(4):
    w1=W[f'ln1_w.{l}']
    S=np.vstack([W[f'W_q.{l}']*w1, W[f'W_k.{l}']*w1, W[f'W_v.{l}']*w1])
    s=sv(S)
    print("layer",l,"stacked qkv sv (every 20):", s[::20], "effrank %.1f"%effrank(s))
# per head QK and OV stats
for l in range(4):
    w1=W[f'ln1_w.{l}']
    for j in range(H):
        sl=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][sl]*w1; Wk=W[f'W_k.{l}'][sl]*w1; Wv=W[f'W_v.{l}'][sl]*w1
        Wo=W[f'W_o.{l}'][:,sl]
        M=Wq.T@Wk/np.sqrt(hd)
        sM=sv(M); 
        OV=Wo@Wv
        sOV=sv(OV)
        ev=np.linalg.eigvals(OV)
        sym=(M+M.T)/2; asym=(M-M.T)/2
        print(f"L{l}H{j} QK fro {np.linalg.norm(M):.2f} top sv {sM[:4]} effrank {effrank(sM):.1f} sym/asym {np.linalg.norm(sym)/np.linalg.norm(asym):.2f} | OV fro {np.linalg.norm(OV):.2f} effrank {effrank(sOV):.1f} eigsum/frosum {ev.real.sum()/np.abs(ev).sum():.2f} trace {np.trace(OV):.2f}")
```