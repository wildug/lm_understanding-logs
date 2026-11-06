<parameter name="code">```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384
Dl=[np.diag(W[f'ln1_w.{l}']) for l in range(4)]
def hp(l,j):
    s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]@Dl[l], W[f'W_k.{l}'][s]@Dl[l], W[f'W_v.{l}'][s]@Dl[l], W[f'W_o.{l}'][:,s]
_,_,Wv2,Wo2=hp(0,2)
u,s_,vt=np.linalg.svd(Wv2)
T=vt[:28].T
def z(C):
    CT=T.T@C@T
    return np.trace(CT)/np.linalg.norm(CT)
srcs=[(l,j) for l in range(3) for j in range(6)]
print("cols = sources L0H0..L2H5 (z of tr(T^T M_dest OV_src T)/fro)")
for l in range(1,4):
    for h in range(6):
        Wq,Wk,Wv,Wo=hp(l,h)
        M=Wq.T@Wk/8
        row=[]
        for (ls,js) in srcs:
            if ls>=l: row.append("  -- "); continue
            _,_,Wvs,Wos=hp(ls,js)
            row.append(f"{z(M@(Wos@Wvs)):+5.1f}")
        print(f"L{l}H{h}:"," ".join(row))
# eigenvalues of C_T for L3H1 via H2
Wq,Wk,Wv,Wo=hp(3,1); M=Wq.T@Wk/8
CT=T.T@(M@(Wo2@Wv2))@T
ev=np.linalg.eigvals(CT)
print("L3H1 via H2: eigs of CT (sorted by real):", np.sort(ev.real)[::-1][:12], " ... ", np.sort(ev.real)[:5])
print("sym part eigen:", np.linalg.eigvalsh((CT+CT.T)/2)[::-1][:8], np.linalg.eigvalsh((CT+CT.T)/2)[:5])
```