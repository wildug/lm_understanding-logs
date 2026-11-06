
<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
H=6; hd=64
for l in range(4):
    g1 = W[f'ln1_w.{l}']
    print("layer",l)
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*g1[None,:]   # 64 x 384
        Wk=W[f'W_k.{l}'][s]*g1[None,:]
        Wv=W[f'W_v.{l}'][s]*g1[None,:]
        Wo=W[f'W_o.{l}'][:,s]            # 384 x 64
        # QK in 64-dim: M = Wq^T Wk /sqrt(hd)
        M = Wq.T@Wk/np.sqrt(hd)
        sv = np.linalg.svd(M,compute_uv=False)
        sym = (M+M.T)/2; asym=(M-M.T)/2
        OV = Wo@Wv   # 384x384
        ev = np.linalg.eigvals(OV)
        copy = ev.real.sum()/np.abs(ev).sum()
        svo = np.linalg.svd(OV,compute_uv=False)
        print(f"H{j}: QK sv {sv[:4]} stable-rank {(sv**2).sum()/sv[0]**2:.2f} sym/asym {np.linalg.norm(sym):.2f}/{np.linalg.norm(asym):.2f} | OV sv {svo[:3]} copy {copy:.3f}")
```