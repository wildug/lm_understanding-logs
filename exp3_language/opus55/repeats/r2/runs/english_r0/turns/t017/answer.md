```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
OVs={}
for l in range(4):
    for j in range(6):
        q,k,v,o=head_mats(l,j); OVs[(l,j)]=o@v
def readfrac(Wr, Out):
    # fraction of output energy of Out (columns) that Wr reads, normalized by random expectation 64/384
    Uo,so,_ = np.linalg.svd(Out, full_matrices=False)
    k = (so>so[0]*0.1).sum()
    P = Uo[:,:k]
    return (np.linalg.norm(Wr@P)**2/np.linalg.norm(Wr)**2)/(k/384), k
srcs = [(l,j) for l in range(3) for j in range(6)]
print('read-enrichment (1 = random). cols:', ' '.join(f'{l}{j}' for l,j in srcs), ' mlp0 mlp1 mlp2')
for (l,j) in [(1,0),(1,2),(2,0),(2,1),(2,2),(3,0),(3,1),(3,2),(3,3),(3,4),(3,5)]:
    q,k,v,o = head_mats(l,j)
    for nm,Wr in [('q',q),('k',k),('v',v)]:
        row=[]
        for src in srcs:
            if src[0]<l: row.append('%4.1f'%readfrac(Wr,OVs[src])[0])
            else: row.append('  . ')
        for m in range(3):
            if m<l: row.append('%4.1f'%readfrac(Wr,W[f'W_proj.{m}'])[0])
            else: row.append('  . ')
        print(f'L{l}H{j}{nm}', ' '.join(row))
```