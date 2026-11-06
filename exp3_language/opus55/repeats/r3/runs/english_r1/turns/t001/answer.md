
```python
import numpy as np
H=6; hd=64; d=384
for name in sorted(W.keys()):
    a=W[name]
    if a.ndim==2:
        print(name,a.shape,'fro %.2f std %.4f'%(np.linalg.norm(a),a.std()))
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']; print(nm,l,'mean %.3f std %.3f min %.3f max %.3f'%(a.mean(),a.std(),a.min(),a.max()), 'top idx',np.argsort(-np.abs(a-a.mean()))[:6])
def heads(l):
    lw=W[f'ln1_w.{l}']
    R=[]
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw; O=W[f'W_o.{l}'][:,s]
        R.append((Q,K,V,O))
    return R
for l in range(4):
    for j,(Q,K,V,O) in enumerate(heads(l)):
        QK=Q.T@K; OV=O@V
        sq=np.linalg.svd(QK,compute_uv=False); so=np.linalg.svd(OV,compute_uv=False)
        sym=np.linalg.norm((QK+QK.T)/2)/np.linalg.norm(QK)
        print(f'L{l}H{j} |Q| {np.linalg.norm(Q):.2f} |K| {np.linalg.norm(K):.2f} |V| {np.linalg.norm(V):.2f} |O| {np.linalg.norm(O):.2f} QKsv',np.round(sq[:6],2),'OVsv',np.round(so[:6],2),'sym %.2f'%sym, 'trQK %.2f'%np.trace(QK))
```