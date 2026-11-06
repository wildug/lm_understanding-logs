
<antml:parameter name="code">```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
d=384; H=6; hd=64
def pr(sv): return (sv.sum()**2)/(sv**2).sum()
heads={}
for l in range(4):
    D=np.diag(W[f'ln1_w.{l}'])
    for j in range(H):
        s=slice(64*j,64*j+64)
        Wq=W[f'W_q.{l}'][s]@D; Wk=W[f'W_k.{l}'][s]@D; Wv=W[f'W_v.{l}'][s]@D
        Wo=W[f'W_o.{l}'][:,s]
        M=Wq.T@Wk/8.0
        sv=np.linalg.svd(M,compute_uv=False)
        OV=Wo@Wv
        ev=np.linalg.eigvals(OV)
        posfrac=ev.real.sum()/np.abs(ev).sum()
        # symmetric part of M: tendency to attend to similar things
        ev2=np.linalg.eigvals(M)
        sym=ev2.real.sum()/np.abs(ev2).sum()
        heads[(l,j)]=(Wq,Wk,Wv,Wo)
        print(f"L{l}H{j}: QK top sv {sv[0]:.2f} {sv[1]:.2f} {sv[2]:.2f} {sv[5]:.2f} {sv[10]:.2f} {sv[20]:.2f} fro {np.linalg.norm(M):.2f} PR {pr(sv):.1f} | QK eig-pos-frac {sym:+.2f} | OV top sv {np.linalg.svd(OV,compute_uv=False)[0]:.2f} eigpos {posfrac:+.2f} tr {ev.real.sum():.2f}")
```