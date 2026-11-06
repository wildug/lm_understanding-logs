<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=250)
H=6; hd=64
def parts(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    q=W[f'W_q.{l}'][s]*g1; k=W[f'W_k.{l}'][s]*g1; v=W[f'W_v.{l}'][s]*g1; o=W[f'W_o.{l}'][:,s]
    return q,k,v,o
print("ln1_w.0 sorted abs top 30:", np.sort(np.abs(W['ln1_w.0']))[::-1][:30])
print("n dims |ln1_w.0|>0.3:", (np.abs(W['ln1_w.0'])>0.3).sum(), " >0.1:",(np.abs(W['ln1_w.0'])>0.1).sum())
print("ln1_w.1 >0.3:", (np.abs(W['ln1_w.1'])>0.3).sum(), "ln1_w.2", (np.abs(W['ln1_w.2'])>0.3).sum(), "ln1_w.3",(np.abs(W['ln1_w.3'])>0.3).sum())
for j in (0,3,1,5):
    q,k,v,o=parts(0,j)
    QK=q.T@k
    ev=np.linalg.eigvals(QK)
    idx=np.argsort(-np.abs(ev))[:16]
    print("L0H",j,"eig mag",np.abs(ev[idx]).round(3))
    print("   angle/pi",(np.angle(ev[idx])/np.pi).round(2))
    s=np.linalg.svd(QK,compute_uv=False)
    print("   full sv n>10%%: %d n>25%%: %d"%((s>0.1*s[0]).sum(),(s>0.25*s[0]).sum()), "stable rank %.1f"%((s**2).sum()/s[0]**2))
# 2D input subspace coordinates
q,k,v,o=parts(0,5)
u,s,vt=np.linalg.svd(o@v)
for i in range(2):
    vec=vt[i]; idx=np.argsort(-np.abs(vec))[:8]
    print("L0H5 input sv dir",i,"top dims",idx,vec[idx].round(2), "ln1_w there",W['ln1_w.0'][idx].round(2))
    vec=u[:,i]; idx=np.argsort(-np.abs(vec))[:8]
    print("L0H5 output dir",i,"top dims",idx,vec[idx].round(2))
# QK of L0H5, H1: the top singular vectors vs input 2D space
for j in (1,2,4,5):
    q,k,v,o=parts(0,j)
    uo,so,vto=np.linalg.svd(o@v)
    Vin=vto[:2].T
    u1,s1,v1t=np.linalg.svd(q.T@k)
    print("L0H",j,"QK sv",s1[:3].round(3)," q-dir frac in OV-input 2D:",np.linalg.norm(Vin.T@u1[:,0]).round(2)," k-dir frac:",np.linalg.norm(Vin.T@v1t[0]).round(2))
```