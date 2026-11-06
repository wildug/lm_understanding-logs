```python
import numpy as np
np.set_printoptions(linewidth=200)
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
Q,K,V,O=hh(0,2); OV02=O@V
Ua,Sa,Vat=np.linalg.svd(Q.T@K)
Ab=np.linalg.svd(np.hstack([Ua[:,:20],Vat[:20].T]))[0][:,:20]; PA=np.eye(d)-Ab@Ab.T
u,s,vt=np.linalg.svd(OV02@PA); T=vt[:40].T
U3,S3,_=np.linalg.svd(W['W_proj.3']); L=U3[:,1:28]
Q1,K1,V1,O1=hh(3,1)
M=L.T@(O1@V1)@T   # copy map: token-ish inputs -> logit space
s=np.linalg.svd(M,compute_uv=False); print('L3H1 copy map L<-T40 sv',np.round(s,2)); print(' ratios',np.round(s[:-1]/s[1:],2))
M2=L.T@(O1@V1)@PA
s=np.linalg.svd(M2,compute_uv=False); print('L3H1 L<- all(minus A) sv',np.round(s,2))
QK=Q1.T@K1
Mi=(QK@OV02)@PA
ev=np.linalg.eigvals(Mi); o=np.argsort(-np.abs(ev)); e=ev[o][:36]
print('L3H1 induction QK*OV02 eig |.|',np.round(np.abs(e),3)); print(' angles',np.round(np.degrees(np.angle(e))).astype(int))
s=np.linalg.svd(Mi,compute_uv=False); print(' sv',np.round(s[:36],3))
# W_fc.0 restricted to T
F=(W['W_fc.0']*W['ln2_w.0'])@P
s=np.linalg.svd(F@T[:,:32],compute_uv=False); print('MLP0 read on T32 sv',np.round(s,1)); print(' ratios',np.round(s[:-1]/s[1:],2))
```