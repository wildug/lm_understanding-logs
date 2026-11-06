<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=200,suppress=True)
hd=64;H=6
S27=np.load('/tmp/S27.npy') if False else None
# rebuild S27 from L0H3
g0=W['ln1_w.0']
s=slice(3*hd,4*hd)
Wq=W['W_q.0'][s]*g0;Wk=W['W_k.0'][s]*g0;Wv=W['W_v.0'][s]*g0;Wo=W['W_o.0'][:,s]
QK=Wq.T@Wk/8;OV=Wo@Wv
U,S,Vt=np.linalg.svd(QK);Uo,So,Vo=np.linalg.svd(OV)
B=np.hstack([Vt[:28].T,Vo[:24].T,U[:,:28]]);Ub,Sb,_=np.linalg.svd(B,full_matrices=False);S27=Ub[:,:27]
# sink dirs: L0 outputs of H1,H2,H4,H5 top-2 left sv
sink=[]
for j in [1,2,4,5]:
    s=slice(j*hd,(j+1)*hd)
    OVj=W['W_o.0'][:,s]@(W['W_v.0'][s]*g0)
    u,_,_=np.linalg.svd(OVj);sink.append(u[:,:2])
sink=np.hstack(sink)
# orthonormalize sink then remove S27 overlap partially -> just build joint basis [sink, S27 orth to sink]
Qs,_=np.linalg.qr(sink)
S_orth=S27-Qs@(Qs.T@S27); Qt,_=np.linalg.qr(S_orth)
rest_dim=384-Qs.shape[1]-Qt.shape[1]
Pq=Qs@Qs.T; Pt=Qt@Qt.T; Pr=np.eye(384)-Pq-Pt
print('dims',Qs.shape[1],Qt.shape[1],rest_dim)
names=['sink','tok','rest']
Ps=[Pq,Pt,Pr]
for l in [1,2]:
    gg=W[f'ln1_w.{l}']
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        M=(W[f'W_q.{l}'][s]*gg).T@(W[f'W_k.{l}'][s]*gg)/8
        # subtract noise? just report fractions
        tot=np.linalg.norm(M)**2
        mat=np.array([[np.linalg.norm(Pa@M@Pb)**2/tot for Pb in Ps] for Pa in Ps])
        print(f'L{l}H{j} (rows q-side: sink,tok,rest; cols k-side):',np.round(mat,2).tolist())
```