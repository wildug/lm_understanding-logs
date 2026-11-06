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
def basis(M,r,side):
    u,s,vt=np.linalg.svd(M)
    return u[:,:r] if side=='left' else vt[:r].T
def ov_in(l,j,r):
    q,k,v,o=parts(l,j); return basis(o@v,r,'right')
def ov_out(l,j,r):
    q,k,v,o=parts(l,j); return basis(o@v,r,'left')
def qk_q(l,j,r):
    q,k,v,o=parts(l,j); return basis(q.T@k,r,'left')
def qk_k(l,j,r):
    q,k,v,o=parts(l,j); return basis(q.T@k,r,'right')
def ov(A,B): # mean squared cos between subspaces
    return float(np.linalg.norm(A.T@B)**2/min(A.shape[1],B.shape[1]))
print("baseline random 28 vs 28:",28/384)
for j in (0,3):
    r=28 if j==3 else 14
    Vin=ov_in(0,j,r)
    for rq in (8,16):
        print("L0H%d OV-in(%d) vs QK q-side(%d): %.2f  vs k-side(%d): %.2f ; q vs k: %.2f"%(j,r,rq,ov(Vin,qk_q(0,j,rq)),rq,ov(Vin,qk_k(0,j,rq)),ov(qk_q(0,j,rq),qk_k(0,j,rq))))
T=ov_in(0,3,28); T0=ov_in(0,0,14)
print("H3 OV-in(28) vs H0 OV-in(14): %.2f"%ov(T,T0))
# 2D subspace of H5 input
D=ov_in(0,5,2)
print("2D input subspace in H3 OV-in(28): %.2f ; in H0 OV-in(14): %.2f; in H3 QK q(16): %.2f k(16): %.2f"%(ov(D,T),ov(D,T0),ov(D,qk_q(0,3,16)),ov(D,qk_k(0,3,16))))
# H0 QK subspaces vs 2D
print("H0 QK q(2) vs 2D: %.2f k(2) vs 2D %.2f"%(ov(D,qk_q(0,0,2)),ov(D,qk_k(0,0,2))))
# L0 MLP reading
g2=W['ln2_w.0']; Wfc=W['W_fc.0']*g2
Pfc=lambda B:(np.linalg.norm(Wfc@B)**2)/np.linalg.norm(Wfc)**2
print("MLP0 fc energy fraction in: H3 out(28) %.2f [base %.2f], H0 out(14) %.2f, 2D out %.2f, H3 OV-in(28)(token?) %.2f"%(Pfc(ov_out(0,3,28)),28/384,Pfc(ov_out(0,0,14)),Pfc(ov_out(0,5,2)),Pfc(T)))
# where do MLP0 proj outputs write: into 2D? into T?
Wp=W['W_proj.0']
Pp=lambda B:(np.linalg.norm(B.T@Wp)**2)/np.linalg.norm(Wp)**2
print("MLP0 proj out energy in 2D(out) %.3f [base %.3f], in T(28) %.2f"%(Pp(ov_out(0,5,2)),2/384,Pp(T)))
# Later layers: K reading: energy fraction of Wk in various subspaces, per layer
D_out=np.linalg.qr(np.concatenate([ov_out(0,j,2) for j in (1,2,4,5)],axis=1))[0]
H3o=ov_out(0,3,28)
for l in (1,2,3):
    g=W[f'ln1_w.{l}']
    for nm in ('W_q','W_k','W_v'):
        M=W[f'{nm}.{l}']*g
        f=lambda B:(np.linalg.norm(M@B)**2)/np.linalg.norm(M)**2
        print("L%d %s energy: 2D-out(%d dims) %.3f [base %.3f]  H3-out(28) %.3f [base %.3f]"%(l,nm,D_out.shape[1],f(D_out),D_out.shape[1]/384,f(H3o),28/384))
```