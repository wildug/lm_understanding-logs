<parameter name="code">```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384
D0=np.diag(W['ln1_w.0'])
s=slice(128,192)
M=(W['W_q.0'][s]@D0).T@(W['W_k.0'][s]@D0)/8.0
uq,sq,vqt=np.linalg.svd(M)
r=16
B=np.concatenate([uq[:,:r], vqt[:r].T],axis=1)
P,_=np.linalg.qr(B)
# keep rank by SVD
uu,ss,_=np.linalg.svd(B,full_matrices=False)
P=uu[:,ss>0.3*ss[0]]
print("P dim",P.shape[1], "baseline frac",P.shape[1]/384)
# broad-head output subspace F: top-3 out dirs of L0 H0,H1,H4,H5
F=[]
for j in [0,1,4,5]:
    sl=slice(64*j,64*j+64)
    OV=W['W_o.0'][:,sl]@(W['W_v.0'][sl]@D0)
    u,s_,vt=np.linalg.svd(OV)
    F.append(u[:,:3])
F=np.concatenate(F,axis=1)
uu,ss,_=np.linalg.svd(F,full_matrices=False); Fb=uu[:,ss>0.3*ss[0]]
print("F dim",Fb.shape[1])
print("overlap P with F:", np.linalg.norm(Fb.T@P)**2/P.shape[1])
for l in range(1,4):
    Dl=np.diag(W[f'ln1_w.{l}'])
    for h in range(6):
        sl=slice(64*h,64*h+64)
        Wq=W[f'W_q.{l}'][sl]@Dl; Wk=W[f'W_k.{l}'][sl]@Dl; Wv=W[f'W_v.{l}'][sl]@Dl
        fq=np.linalg.norm(Wq@P)**2/np.linalg.norm(Wq)**2
        fk=np.linalg.norm(Wk@P)**2/np.linalg.norm(Wk)**2
        fv=np.linalg.norm(Wv@P)**2/np.linalg.norm(Wv)**2
        gq=np.linalg.norm(Wq@Fb)**2/np.linalg.norm(Wq)**2
        gk=np.linalg.norm(Wk@Fb)**2/np.linalg.norm(Wk)**2
        # QK energy in PxP
        Mx=Wq.T@Wk
        pp=np.linalg.norm(P.T@Mx@P)**2/np.linalg.norm(Mx)**2
        print(f"L{l}H{h}: Q in P {fq:.2f} K in P {fk:.2f} V in P {fv:.2f} | Q in F {gq:.2f} K in F {gk:.2f} | QK PxP energy {pp:.3f}")
```