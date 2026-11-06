<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64; d=384
def hm(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*g1[None,:], W[f'W_k.{l}'][s]*g1[None,:], W[f'W_v.{l}'][s]*g1[None,:], W[f'W_o.{l}'][:,s])
# subspaces
q,k,v,o=hm(0,3); M3=q.T@k/8
u,s,vt=np.linalg.svd(M3)
B=np.hstack([u[:,:26],vt[:26].T]); Uu,_,_=np.linalg.svd(B,full_matrices=False)
T=Uu[:,:28]
PN=np.eye(d)-T@T.T
def ovout(j,k_):
    a,b,c,e=hm(0,j); OV=e@c
    uu,ss,vv=np.linalg.svd(OV); return uu[:,:k_]
O3=ovout(3,20); O0=ovout(0,12)
S2=np.linalg.svd(np.hstack([ovout(1,2),ovout(2,2),ovout(4,2),ovout(5,2)]),full_matrices=False)[0][:,:3]
# pos subspace from H0/H3 value inputs (non-T)
Vc=[]
for j in [0,3]:
    a,b,c,e=hm(0,j); OV=e@c
    uu,ss,vv=np.linalg.svd(OV@PN); Vc.append(vv[:20].T)
Pi=np.linalg.svd(np.hstack(Vc),full_matrices=False)[0][:,:26]
Mp=np.linalg.svd(W['W_proj.0'],full_matrices=False)[0][:,:64]
subs={'S2':S2,'O3':O3,'O0':O0,'T':T,'Pos':Pi,'MLP0top64':Mp}
print({k_:v_.shape[1] for k_,v_ in subs.items()}, "baseline = dim/384")
def en(vec,Bm): return float(np.linalg.norm(Bm.T@vec)**2)
for l in [1,2]:
    print("layer",l)
    for j in range(H):
        q,k,v,o=hm(l,j); M=q.T@k/8
        uu,ss,vv=np.linalg.svd(M)
        for c in range(3):
            print(f" H{j} comp{c} sv {ss[c]:.2f} | q-side:",{k_:round(en(uu[:,c],b_),2) for k_,b_ in subs.items()}," k-side:",{k_:round(en(vv[c],b_),2) for k_,b_ in subs.items()})
```