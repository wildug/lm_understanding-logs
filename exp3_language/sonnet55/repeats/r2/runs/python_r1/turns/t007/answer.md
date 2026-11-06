
<invoke name="x">
</invoke>
```python
import numpy as np
d=384;H=6;hd=64
def sl(j): return slice(j*hd,(j+1)*hd)
def QKM(l,j):
    D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][sl(j)]@D).T@(W[f'W_k.{l}'][sl(j)]@D)/np.sqrt(hd)
def OVM(l,j):
    D=np.diag(W[f'ln1_w.{l}'])
    return W[f'W_o.{l}'][:,sl(j)]@(W[f'W_v.{l}'][sl(j)]@D)
def outsub(l,j,k):
    U,s,Vt=np.linalg.svd(OVM(l,j));return U[:,:k]
subs={}
subs['L0H4_2']=outsub(0,4,2)
subs['L0H0_2']=outsub(0,0,2)
subs['L0H4+H0_4']=np.linalg.qr(np.hstack([outsub(0,4,2),outsub(0,0,2)]))[0]
for j in [1,2,3,5]: subs[f'L0H{j}_20']=outsub(0,j,20)
U,s,Vt=np.linalg.svd(W['W_proj.0'])
print("W_proj.0 sv",np.round(s[[0,1,2,3,4,5,10,20,40,80]],2))
subs['MLP0_1']=U[:,:1]; subs['MLP0_5']=U[:,:5]; subs['MLP0_20']=U[:,:20]
# input subspace of L0H4 V (what it reads)
for name,S in subs.items():
    k=S.shape[1]
    print(f"== {name} (dim {k}, baseline {k/384:.3f})")
    for l in [1,2,3]:
        rq=[];rk=[]
        for j in range(H):
            M=QKM(l,j);n=np.linalg.norm(M)**2
            rq.append(np.linalg.norm(S.T@M)**2/n); rk.append(np.linalg.norm(M@S)**2/n)
        print(f"  L{l} query-side",np.round(rq,2)," key-side",np.round(rk,2))
```