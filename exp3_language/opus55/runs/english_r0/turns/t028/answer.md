```python
import numpy as np
hd=64
w0=W['ln1_w.0']
def QK(l,h):
    s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
A2=QK(0,2); A3=QK(0,3)
ev,V=np.linalg.eig(A2); o=np.argsort(-np.abs(ev))[:24]
e3,V3=np.linalg.eig(A3); o3=np.argsort(-np.abs(e3))[:3]
print('A3 top eig',np.round(e3[o3],2))
U3,S3,Vt3=np.linalg.svd(A3); print('A3 sv',np.round(S3[:6],2))
qd=U3[:,:2]; kd=Vt3[:2].T
done=set()
for i in o:
    key=round(abs(ev[i]),3)
    if key in done: continue
    done.add(key)
    vr=np.real(V[:,i]); vi=np.imag(V[:,i])
    B=np.linalg.qr(np.stack([vr,vi],1) if np.linalg.norm(vi)>1e-6 else vr[:,None])[0]
    print(np.round(ev[i],2),'phase',round(float(np.degrees(np.angle(ev[i]))),0),'A3 q',np.round(np.linalg.norm(B.T@qd,axis=0),2),'k',np.round(np.linalg.norm(B.T@kd,axis=0),2))
# L0H3 V output vs uniform outputs
print('L0H3 OV sv',np.round(np.linalg.svd(OV(0,3),compute_uv=False)[:6],2))
```