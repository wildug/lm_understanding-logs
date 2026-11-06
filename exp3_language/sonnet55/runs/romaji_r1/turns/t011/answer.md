<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def parts(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    q=W[f'W_q.{l}'][s]*g1; k=W[f'W_k.{l}'][s]*g1; v=W[f'W_v.{l}'][s]*g1; o=W[f'W_o.{l}'][:,s]
    return q,k,v,o
q3,k3,v3,o3=parts(0,3)
OV3=o3@v3
u,s,vt=np.linalg.svd(OV3)
T=vt[:28].T
# position-ish subspace estimate: H3 QK subspaces (q and k, top 24 each) minus T overlap
QK3=q3.T@k3
uq,sq,vq=np.linalg.svd(QK3)
Pq=np.linalg.qr(np.concatenate([uq[:,:24],vq[:24].T],axis=1))[0]
print("H3 QK-subspace dim",Pq.shape[1]," overlap with T:",np.linalg.norm(Pq.T@T)**2/28)
# 2D in space
ovs=[]
for j in (1,2,4,5):
    q,k,v,o=parts(0,j); ovs.append(o@v)
u2,s2,vt2=np.linalg.svd(np.concatenate(ovs,axis=0)); D=vt2[:2].T
for j in (0,1,2,4,5):
    q,k,v,o=parts(0,j); QK=q.T@k
    uu,ss,vv=np.linalg.svd(QK)
    for i in range(2 if j==0 else 1):
        kv=vv[i]; qv=uu[:,i]
        f=lambda B,x:float(np.linalg.norm(B.T@x)**2)
        print("L0H%d sv%d=%.2f: k-side: in T %.2f, in 2Din %.2f, in H3-QKsubspace %.2f | q-side: in T %.2f, in 2Din %.2f, in H3-QKsub %.2f"%(j,i,ss[i],f(T,kv),f(D,kv),f(Pq,kv),f(T,qv),f(D,qv),f(Pq,qv)))
# the cosine between k-side vectors of H1,H2,H4,H5
ks=[];qs=[]
for j in (1,2,4,5):
    q,k,v,o=parts(0,j); uu,ss,vv=np.linalg.svd(q.T@k); ks.append(vv[0]); qs.append(uu[:,0])
print("cos k-sides H1,2,4,5:\n",np.array([[abs(a@b) for b in ks] for a in ks]))
print("cos q-sides:\n",np.array([[abs(a@b) for b in qs] for a in qs]))
```