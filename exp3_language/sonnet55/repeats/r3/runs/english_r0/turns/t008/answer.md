<parameter name="code">```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384
D0=np.diag(W['ln1_w.0'])
s=slice(128,192)
M2=(W['W_q.0'][s]@D0).T@(W['W_k.0'][s]@D0)/8.0
uq,sq,vqt=np.linalg.svd(M2)
B=np.concatenate([uq[:,:16], vqt[:16].T],axis=1)
uu,ss,_=np.linalg.svd(B,full_matrices=False); P=uu[:,ss>0.3*ss[0]]
fin={}
for j in range(6):
    sl=slice(64*j,64*j+64)
    Wv=W['W_v.0'][sl]@D0; Wo=W['W_o.0'][:,sl]
    u,s_,vt=np.linalg.svd(Wo@Wv)
    fin[j]=vt[:3]
    print(f"L0H{j}: top3 in-dirs frac in P:", [round(float(np.linalg.norm(P.T@vt[t])**2),3) for t in range(3)], " sv", s_[:3])
# Q/K structure of broad heads: a,b vectors and cosines with f
for j in [0,1,3,4,5]:
    sl=slice(64*j,64*j+64)
    M=(W['W_q.0'][sl]@D0).T@(W['W_k.0'][sl]@D0)/8.0
    u,s_,vt=np.linalg.svd(M)
    a=u[:,0]; b=vt[0]
    print(f"L0H{j}: QK sv {s_[0]:.3f}; cos(a,b)={a@b:+.2f}; q-dir vs f1 {a@fin[j][0]:+.2f}, k-dir vs f1 {b@fin[j][0]:+.2f}; q-dir in P {np.linalg.norm(P.T@a)**2:.2f} k-dir in P {np.linalg.norm(P.T@b)**2:.2f}")
    # cross-head: key direction vs H0's f1
    print("    k-dir cos with f1 of H0,H1,H4,H5:", [round(float(abs(b@fin[k][0])),2) for k in [0,1,4,5]], " q-dir:", [round(float(abs(a@fin[k][0])),2) for k in [0,1,4,5]])
# L1 Q structure: top left singular vecs (q side) vs token feature f1 of H0
Dl1=np.diag(W['ln1_w.1'])
for h in range(6):
    sl=slice(64*h,64*h+64)
    Mx=(W['W_q.1'][sl]@Dl1).T@(W['W_k.1'][sl]@Dl1)/8
    u,s_,vt=np.linalg.svd(Mx)
    print(f"L1H{h} QK top3 sv {s_[:3]}  q-dir1 vs f1(H0) {u[:,0]@fin[0][0]:+.2f} in P {np.linalg.norm(P.T@u[:,0])**2:.2f}; q-dir2 vs f1 {u[:,1]@fin[0][0]:+.2f}; cos(q1,q1 of L1H0)", end=" ")
    if h==0: u0=u[:,0]
    print(f"{u[:,0]@u0:+.2f}")
```