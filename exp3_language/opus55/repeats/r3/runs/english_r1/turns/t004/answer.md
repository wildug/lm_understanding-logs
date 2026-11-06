```python
import numpy as np
H=6; hd=64; d=384
lw=W['ln1_w.0']; lb=W['ln1_b.0']
def hd0(j,l=0):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]
Q2,K2,V2,O2=hd0(2)
U,S,Vt=np.linalg.svd(Q2.T@K2)
print('L0H2 QK sv',np.round(S[:64],1))
for j in range(6):
    Q,K,V,O=hd0(j)
    OV=O@V
    u,s,vt=np.linalg.svd(OV)
    print(f'L0H{j} OV sv',np.round(s[:5],2))
    for r in range(3):
        a=u[:,r]; b=vt[r]
        ia=np.argsort(-np.abs(a))[:5]; ib=np.argsort(-np.abs(b))[:5]
        print(f'   r{r} out dims',ia,np.round(a[ia],2),'mass5 %.2f'%(np.sum(a[ia]**2)),' in dims',ib,np.round(b[ib],2),'mass5 %.2f'%(np.sum(b[ib]**2)))
    # overlap of OV input space with L0H2 QK spaces
    for k in [10,20,40]:
        Pq=U[:,:k]; Pk=Vt[:k].T
        print(f'   in-space overlap with L0H2 QK top{k}: q-side %.2f k-side %.2f'%(np.sum((vt[:3]@Pq)**2)/3, np.sum((vt[:3]@Pk)**2)/3))
    # bias-induced key preference
    qb=(W['W_q.0'][slice(j*hd,(j+1)*hd)]@lb)
    kpref=K.T@qb/8
    print('   |key-pref from q-bias| %.3f ; |QK|_2 %.3f'%(np.linalg.norm(kpref), np.linalg.svd(Q.T@K/8,compute_uv=False)[0]))
for dd in [222,72,78,360,103,254,25,162,60]:
    print('dim',dd,'ln1_w.0 %.3f ln1_b.0 %.3f ln2_w.0 %.3f ln1_w.1 %.3f ln1_b.1 %.3f'%(W['ln1_w.0'][dd],W['ln1_b.0'][dd],W['ln2_w.0'][dd],W['ln1_w.1'][dd],W['ln1_b.1'][dd]))
```