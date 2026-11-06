<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
H=6; hd=64
g0=W['ln1_w.0']
P=np.eye(384)-np.ones((384,384))/384
def blocks(l,j):
    s_=slice(j*hd,(j+1)*hd); g=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s_]*g, W[f'W_k.{l}'][s_]*g, W[f'W_v.{l}'][s_]*g, W[f'W_o.{l}'][:,s_]
# pos subspace from L0H2 Q,K
q0=(W['W_q.0'][2*hd:3*hd]*g0)@P; k0=(W['W_k.0'][2*hd:3*hd]*g0)@P
def rs(M,r):
    u,s,vt=np.linalg.svd(M,full_matrices=False); return vt[:r].T
B=np.hstack([rs(q0,14),rs(k0,14)])
uu,ss,_=np.linalg.svd(B,full_matrices=False)
Ppos=uu[:,ss>0.5]; print("pos subspace dim",Ppos.shape[1], ss[:30])
# full E60
M0=np.vstack([W[f'W_{n}.0']*g0 for n in 'qkv'])@P
u,s,vt=np.linalg.svd(M0,full_matrices=False); E=vt[:60].T
# token-ish = E minus Ppos
Pp=Ppos@Ppos.T
Et=E-Pp@E; ue,se,_=np.linalg.svd(Et,full_matrices=False); Ptok=ue[:,se>0.5]; print("tok-ish dim",Ptok.shape[1])
d=Ppos.shape[1]; dt=Ptok.shape[1]
print("baselines pos %.3f tok %.3f"%(d/384,dt/384))
print("head: energy fraction of Q,K,V reading in Ppos / Ptok ; QK energy in pos-pos, tok-tok")
for l in range(0,4):
    for j in range(H):
        Wq,Wk,Wv,Wo=blocks(l,j)
        fp=[np.linalg.norm(M@Ppos)**2/np.linalg.norm(M)**2 for M in (Wq,Wk,Wv)]
        ft=[np.linalg.norm(M@Ptok)**2/np.linalg.norm(M)**2 for M in (Wq,Wk,Wv)]
        QK=Wq.T@Wk
        qp=np.linalg.norm(Ppos.T@QK@Ppos)**2/np.linalg.norm(QK)**2
        qt=np.linalg.norm(Ptok.T@QK@Ptok)**2/np.linalg.norm(QK)**2
        print("L%dH%d pos QKV %.2f %.2f %.2f | tok QKV %.2f %.2f %.2f | QK pospos %.2f toktok %.2f"%(l,j,*fp,*ft,qp,qt))
# L1 eigenvalue structure
for l in [1]:
    for j in range(2):
        Wq,Wk,Wv,Wo=blocks(l,j); ev=np.linalg.eigvals(Wq.T@Wk)
        idx=np.argsort(-np.abs(ev))[:16]
        print(l,j,np.abs(ev[idx])); print(np.degrees(np.angle(ev[idx])))
```