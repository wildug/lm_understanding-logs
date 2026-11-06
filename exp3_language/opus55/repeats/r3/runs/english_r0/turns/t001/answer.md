```python
import numpy as np
names = sorted(W.keys())
for k in names:
    a=W[k]; print(k, a.shape, round(float(np.linalg.norm(a)),3), round(float(a.mean()),5), round(float(a.std()),5))
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']; print(l,nm, np.round(np.percentile(a,[0,5,25,50,75,95,100]),3))
for l in range(4):
    lw=W[f'ln1_w.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        Wq=W[f'W_q.{l}'][s]*lw; Wk=W[f'W_k.{l}'][s]*lw; Wv=W[f'W_v.{l}'][s]*lw; Wo=W[f'W_o.{l}'][:,s]
        QK=Wq.T@Wk; OV=Wo@Wv
        sq=np.linalg.svd(QK,compute_uv=False); so=np.linalg.svd(OV,compute_uv=False)
        print(l,j,'QK',np.round(sq[:5],2),'fro',round(float(np.linalg.norm(QK)),2),'| OV',np.round(so[:5],2),'fro',round(float(np.linalg.norm(OV)),2),
              '| trQK/fro',round(float(np.trace(QK)/np.linalg.norm(QK)),2),'trOV/fro',round(float(np.trace(OV)/np.linalg.norm(OV)),2),
              '| q',round(float(np.linalg.norm(W[f"W_q.{l}"][s])),2),'k',round(float(np.linalg.norm(W[f"W_k.{l}"][s])),2),
              'v',round(float(np.linalg.norm(W[f"W_v.{l}"][s])),2),'o',round(float(np.linalg.norm(Wo)),2))
```