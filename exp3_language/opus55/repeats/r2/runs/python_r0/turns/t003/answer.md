```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
w1=W['ln1_w.0']; print('dims ln1_w.0 >0.5:', (w1>0.5).sum(), '>0.3:',(w1>0.3).sum(), '<0.1:',(w1<0.1).sum())
print(np.sort(w1)[::-1][:60])
for l in range(4):
    w=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}']*w; Wk=W[f'W_k.{l}']*w; Wv=W[f'W_v.{l}']*w; Wo=W[f'W_o.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        QK=Wq[s].T@Wk[s]; OV=Wo[:,s]@Wv[s]
        sv=np.linalg.svd(QK,compute_uv=False); so=np.linalg.svd(OV,compute_uv=False)
        ev=np.linalg.eigvals(QK); 
        pos=ev.real.sum()/np.abs(ev).sum()
        evo=np.linalg.eigvals(OV); poso=evo.real.sum()/np.abs(evo).sum()
        print(f'L{l}H{j} QKnorm={np.linalg.norm(QK):.2f} sv={sv[:6]} effrank={(sv.sum()**2/(sv**2).sum()):.1f} QKeigpos={pos:.2f} | OV sv={so[:4]} OVeigpos={poso:.2f}')
```