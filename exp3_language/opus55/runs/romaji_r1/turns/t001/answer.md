```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
d=384; H=6; hd=64
for l in range(4):
    print("layer",l)
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']; print(f"  {nm}: mean {a.mean():.3f} std {a.std():.3f} min {a.min():.3f} max {a.max():.3f}")
    for nm in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        a=W[f'{nm}.{l}']; print(f"  {nm}: shape {a.shape} fro {np.linalg.norm(a):.2f} std {a.std():.4f}")
    g=W[f'ln1_w.{l}']
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*g; Wk=W[f'W_k.{l}'][s]*g; Wv=W[f'W_v.{l}'][s]*g; Wo=W[f'W_o.{l}'][:,s]
        QK=Wq.T@Wk/8.0; OV=Wo@Wv
        sq=np.linalg.svd(QK,compute_uv=False); so=np.linalg.svd(OV,compute_uv=False)
        asym=np.linalg.norm(QK-QK.T)/np.linalg.norm(QK+QK.T)
        ev=np.linalg.eigvals(OV); evq=np.linalg.eigvals(QK)
        print(f"  H{j}: |Wq| {np.linalg.norm(Wq):.2f} |Wk| {np.linalg.norm(Wk):.2f} |Wv| {np.linalg.norm(Wv):.2f} |Wo| {np.linalg.norm(Wo):.2f} QKsv {sq[:4]} QKfro {np.linalg.norm(QK):.2f} asym {asym:.2f} trQK {np.trace(QK):.2f} | OVsv {so[:3]} OVtr {np.trace(OV):.3f} OVeig_re_frac {ev.real.sum()/np.abs(ev).sum():.2f}")
```