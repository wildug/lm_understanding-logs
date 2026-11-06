```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
MA=[];MB=[]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v); MA.append(vt[:2]*s[:2,None]); MB.append((u[:,:2]*s[:2]).T)
A=np.linalg.svd(np.vstack(MA))[2][:2]; B=np.linalg.svd(np.vstack(MB))[2][:2]
# NB A is in "x-hat * ln1_w" coordinates? we folded ln1_w into W, so A is in x-hat coords (normalized residual).
# convert to residual coords: x-hat_k = (x_k - mu)/sigma * w_k ... so reading x-hat direction a corresponds to residual direction a*w
w0=W['ln1_w.0']; Ares=A*w0; Ares=np.linalg.qr(Ares.T)[0].T
print("principal cos A(res coords) vs B:", np.linalg.svd(Ares@B.T,compute_uv=False))
q3,k3,v3,o3=H(0,3); T=np.linalg.svd(o3@v3)[2][:20]; Tres=np.linalg.qr((T*w0).T)[0].T
q0,k0,v0,o0=H(0,0); T0=np.linalg.svd(o0@v0)[2][:20]; T0res=np.linalg.qr((T0*w0).T)[0].T
print("H0 OV-in vs H3 OV-in principal cos:", np.linalg.svd(T0res@Tres.T,compute_uv=False).round(2))
Wfc=W['W_fc.0']*W['ln2_w.0']
nrm=np.linalg.norm(Wfc)
for name,S in [("A",Ares),("B",B),("T(H3 OVin)",Tres),("T0(H0 OVin)",T0res)]:
    print(name, "frac of W_fc.0 reading:", (np.linalg.norm(Wfc@S.T)/nrm).round(3), " baseline", np.sqrt(S.shape[0]/384).round(3))
# output side of H3 and H0
O3=np.linalg.svd(o3@v3)[0][:,:20].T; O0=np.linalg.svd(o0@v0)[0][:,:20].T
for name,S in [("H3 out",O3),("H0 out",O0)]:
    print(name, "frac of W_fc.0 reading:", (np.linalg.norm(Wfc@S.T)/nrm).round(3))
# W_fc.0 top input singular directions overlap
uf,sf,vf=np.linalg.svd(Wfc); print("Wfc sv", sf[:8].round(1))
for i in range(6): print(i, "top fc dir in A %.2f B %.2f T %.2f T0 %.2f H3out %.2f H0out %.2f"%tuple(np.linalg.norm(S@vf[i]) for S in [Ares,B,Tres,T0res,O3,O0]))
```