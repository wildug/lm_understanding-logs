<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
H=6; hd=64
g0=W['ln1_w.0']
P=np.eye(384)-np.ones((384,384))/384
q0=(W['W_q.0'][2*hd:3*hd]*g0)@P; k0=(W['W_k.0'][2*hd:3*hd]*g0)@P
def rs(M,r):
    u,s,vt=np.linalg.svd(M,full_matrices=False); return vt[:r].T
B=np.hstack([rs(q0,14),rs(k0,14)]); uu,ss,_=np.linalg.svd(B,full_matrices=False); Ppos=uu[:,ss>0.5]
M0=np.vstack([W[f'W_{n}.0']*g0 for n in 'qkv'])@P
u,s,vt=np.linalg.svd(M0,full_matrices=False); E=vt[:60].T
Et=E-Ppos@(Ppos.T@E); ue,se,_=np.linalg.svd(Et,full_matrices=False); Ptok=ue[:,se>0.5]
rest=lambda x: 1-np.linalg.norm(Ppos.T@x)**2-np.linalg.norm(Ptok.T@x)**2
print("head  sv1 sv2 | Qdir1 pos tok other | Kdir1 pos tok other | Qdir2 pos tok | Kdir2 pos tok")
for j in range(H):
    Wq=(W['W_q.0'][j*hd:(j+1)*hd]*g0)@P; Wk=(W['W_k.0'][j*hd:(j+1)*hd]*g0)@P
    u,s,vt=np.linalg.svd(Wq.T@Wk)
    f=lambda x:(np.linalg.norm(Ppos.T@x)**2,np.linalg.norm(Ptok.T@x)**2)
    a=u[:,0];b=vt[0];a2=u[:,1];b2=vt[1]
    print(j,"%.2f %.2f | %.2f %.2f %.2f | %.2f %.2f %.2f | %.2f %.2f | %.2f %.2f"%(s[0],s[1],*f(a),rest(a),*f(b),rest(b),*f(a2),*f(b2)))
# signs: Is the top singular pair 'same sign' (pos eig)? compute a.b sign alignment & u^T QK v
```