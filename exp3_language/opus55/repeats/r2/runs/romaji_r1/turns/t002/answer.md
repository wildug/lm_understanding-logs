```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
for l in range(4):
    print("layer",l)
    a=W[f'ln1_w.{l}']; print(" ln1_w quantiles", np.quantile(a,[0,.05,.25,.5,.75,.95,1]))
    a=W[f'ln2_w.{l}']; print(" ln2_w quantiles", np.quantile(a,[0,.05,.25,.5,.75,.95,1]))
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        q=W[f'W_q.{l}'][s]*W[f'ln1_w.{l}']; k=W[f'W_k.{l}'][s]*W[f'ln1_w.{l}']; v=W[f'W_v.{l}'][s]*W[f'ln1_w.{l}']; o=W[f'W_o.{l}'][:,s]
        QK=q.T@k; OV=o@v
        sqk=np.linalg.svd(QK,compute_uv=False); sov=np.linalg.svd(OV,compute_uv=False)
        ev=np.linalg.eigvals(QK); evo=np.linalg.eigvals(OV)
        print(f" H{j} |QK|={np.linalg.norm(QK):.2f} sv {sqk[:6]} eff.rank {(sqk.sum()**2/(sqk**2).sum()):.1f} | eigQK re-sum/abs {ev.real.sum()/np.abs(ev).sum():.2f} | |OV|={np.linalg.norm(OV):.2f} sv {sov[:4]} effr {(sov.sum()**2/(sov**2).sum()):.1f} eigOV {evo.real.sum()/np.abs(evo).sum():.2f}")
```