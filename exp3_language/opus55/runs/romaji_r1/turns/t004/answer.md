```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
for l in [0,1]:
  g=W[f'ln1_w.{l}']; b=W[f'ln1_b.{l}']
  for j in range(6):
    s=slice(j*hd,(j+1)*hd)
    Wq=W[f'W_q.{l}'][s]*g; Wk=W[f'W_k.{l}'][s]*g; Wv=W[f'W_v.{l}'][s]*g; Wo=W[f'W_o.{l}'][:,s]
    QK=Wq.T@Wk/8; OV=Wo@Wv
    sq=np.linalg.svd(QK,compute_uv=False); so=np.linalg.svd(OV,compute_uv=False)
    sk=np.linalg.svd(Wk,compute_uv=False); sqq=np.linalg.svd(Wq,compute_uv=False); sv=np.linalg.svd(Wv,compute_uv=False)
    print(f"L{l}H{j} QK sv:",sq[:40:2]); print("     OV sv:",so[:40:2])
    print("     Wq sv:",sqq[:20:2]," Wk sv:",sk[:20:2]," Wv sv:", sv[:20:2])
    q0=W[f'W_q.{l}'][s]@b; k0=W[f'W_k.{l}'][s]@b
    # constant query bias -> key preference vector
    kp=Wk.T@q0/8
    print("     |q0|",np.linalg.norm(q0).round(3),"|keypref vec|",np.linalg.norm(kp).round(3))
```