```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
q,k,v,o = head_mats(0,2)
OV02 = o@v
U,s,Vt = np.linalg.svd(OV02)
T = Vt[:28].T; To = U[:,:28]
F = W['W_fc.0']*W['ln2_w.0'][None,:]
ft = F@T; fo = F@To
nt = np.linalg.norm(ft,axis=1); no = np.linalg.norm(fo,axis=1); nf=np.linalg.norm(F,axis=1)
print('neuron norm pct', np.percentile(nf,[5,25,50,75,95]))
print('frac in T pct', np.percentile((nt/nf)**2,[5,25,50,75,95]), 'random expect', 28/384)
print('frac in To pct', np.percentile((no/nf)**2,[5,25,50,75,95]))
# cosine similarity structure among top neurons in T space
idx = np.argsort(-nt)[:600]
X = ft[idx]/nt[idx,None]
C = X@X.T
print('cos sim pct (offdiag)', np.percentile(C[np.triu_indices(len(idx),1)],[1,5,50,95,99,99.9]))
# count near-duplicates: for each neuron, max cos with others
np.fill_diagonal(C,-1)
print('max cos pct', np.percentile(C.max(1),[5,25,50,75,95]))
```