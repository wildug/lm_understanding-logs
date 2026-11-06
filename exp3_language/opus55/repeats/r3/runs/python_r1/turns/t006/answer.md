```python
import numpy as np
hd=64
def heads(l):
    w=W[f'ln1_w.{l}']
    out=[]
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]*w; Wk=W[f'W_k.{l}'][s]*w; Wv=W[f'W_v.{l}'][s]*w; Wo=W[f'W_o.{l}'][:,s]
        out.append((Wq,Wk,Wv,Wo))
    return out
for l in range(4):
    for j,(Wq,Wk,Wv,Wo) in enumerate(heads(l)):
        QK=Wq.T@Wk; OV=Wo@Wv
        ev=np.linalg.eigvals(QK); evo=np.linalg.eigvals(OV)
        pq=float(ev.real.sum()/np.abs(ev).sum()); po=float(evo.real.sum()/np.abs(evo).sum())
        sq=np.linalg.svd(QK,compute_uv=False); so=np.linalg.svd(OV,compute_uv=False)
        print(f'L{l}H{j} |q|={np.linalg.norm(Wq):.1f} |k|={np.linalg.norm(Wk):.1f} |v|={np.linalg.norm(Wv):.1f} |o|={np.linalg.norm(Wo):.1f} QKsv={sq[:4].round(1)} effr={(sq.sum()**2/(sq**2).sum()):.1f} QKpos={pq:.2f} OVsv={so[:3].round(2)} OVpos={po:.2f}')
```