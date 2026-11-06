```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
q3,k3,v3,o3=H(0,3); OV=o3@v3
sv=np.linalg.svd(OV,compute_uv=False)
T=np.linalg.svd(OV)[2][:18]
q0,k0,v0,o0=H(0,0); T0=np.linalg.svd(o0@v0)[2][:18]
for name,(q,k) in [("H3",(q3,k3)),("H0",(q0,k0))]:
    QK=q.T@k; ev,evec=np.linalg.eig(QK); idx=np.argsort(-np.abs(ev))
    print(name)
    for i in idx[:36]:
        if ev[i].imag< -1e-9: continue
        vec=evec[:,i]
        P=np.linalg.qr(np.stack([vec.real,vec.imag],1))[0] if abs(ev[i].imag)>1e-9 else (vec.real/np.linalg.norm(vec.real))[:,None]
        print(f"  {abs(ev[i]):.2f}@{np.degrees(np.angle(ev[i])):.0f}: overlap T(H3 OVin) {np.linalg.norm(T@P)/np.sqrt(P.shape[1]):.2f}  T0 {np.linalg.norm(T0@P)/np.sqrt(P.shape[1]):.2f}")
print("baseline", np.sqrt(18/384))
```