```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
hm={j:headmats(0,j) for j in range(6)}
P=topin(np.vstack([hm[1][0],hm[1][1],hm[5][0],hm[5][1]]),16)
E0=topin(np.hstack([topin(hm[1][3]@hm[1][2],20),topin(hm[5][3]@hm[5][2],20)]).T,28)
Eo=E0-P@(P.T@E0); Eo=np.linalg.svd(Eo,full_matrices=False)[0][:,:24]
fc=W['W_fc.0']*W['ln2_w.0']; pj=W['W_proj.0']
for d in [123,146,307,273]:
    col=pj[d]; idx=np.argsort(-np.abs(col))[:6]
    print('dim',d,'top writer neurons',idx.tolist(), col[idx].round(2).tolist())
    for n in idx[:4]:
        f=fc[n]; 
        print('   neuron',n,'|in|',round(float(np.linalg.norm(f)),2),'inE',round(float(np.linalg.norm(Eo.T@f)**2/np.linalg.norm(f)**2),2),'inP',round(float(np.linalg.norm(P.T@f)**2/np.linalg.norm(f)**2),2),'kurt',round(float((f**4).sum()/(f**2).sum()**2*384),1),'top dims',np.argsort(-np.abs(f))[:4].tolist(), 'bias-ish (ln2_b.0 contribution)', round(float(W['W_fc.0'][n]@W['ln2_b.0']),2))
# neuron norm distribution of W_proj.0 columns
cn=np.linalg.norm(pj,axis=0); print('W_proj.0 col norms pct', np.percentile(cn,[50,90,99,100]).round(2))
```