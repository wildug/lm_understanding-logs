
<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
H=6;hd=64;d=384
def sig_rank(A):
    s=np.linalg.svd(A,compute_uv=False)
    m,n=A.shape
    sigma=np.median(s)/ (np.sqrt(n)*0.995)  # approx median for m<<n
    edge=sigma*(np.sqrt(n)+np.sqrt(m))
    return int((s>1.1*edge).sum()), s[0]/edge, sigma
for l in range(4):
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        r=[]
        for nm,A in [('q',W[f'W_q.{l}'][s]),('k',W[f'W_k.{l}'][s]),('v',W[f'W_v.{l}'][s]),('o',W[f'W_o.{l}'][:,s].T)]:
            n_,top,sg=sig_rank(A); r.append(f'{nm}:{n_:2d}/{top:.1f}/{sg:.3f}')
        print(f'L{l}H{j}',' '.join(r))
    # MLP
    for nm in ['W_fc','W_proj']:
        A=W[f'{nm}.{l}']
        if A.shape[0]<A.shape[1]: A2=A
        else: A2=A.T
        s=np.linalg.svd(A2,compute_uv=False)
        print(f'L{l} {nm} sv top',np.round(s[:6],1),'median',np.round(np.median(s),2),'ratio',round(s[0]/np.median(s),1))
```