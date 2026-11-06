
<invoke_placeholder>
</invoke_placeholder>

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384; hd=64
def hs(n,l,j): return W[f"{n}.{l}"][64*j:64*j+64]
def Wo(l,j): return W[f"W_o.{l}"][:,64*j:64*j+64]
w0=W["ln1_w.0"]; b0=W["ln1_b.0"]
print("ln1_w.0 sorted desc (first 60):", np.sort(w0)[::-1][:60])
print("count |w|>0.3:",(np.abs(w0)>0.3).sum()," >0.6:",(np.abs(w0)>0.6).sum()," <0.05:",(np.abs(w0)<0.05).sum())
# effective QK for L0
P=np.eye(d)-np.ones((d,d))/d
for j in range(6):
    Q=hs("W_q",0,j)*w0[None,:]; K=hs("W_k",0,j)*w0[None,:]
    Q=Q@P; K=K@P
    M=Q.T@K/8
    U,S,Vt=np.linalg.svd(M)
    print("L0H%d eff QK sv:"%j, S[:8], " ||M||_F %.2f"%np.linalg.norm(M))
    # overlap of Q row space and K row space
    uq=np.linalg.svd(Q,full_matrices=False)[2]; uk=np.linalg.svd(K,full_matrices=False)[2]
    sv=np.linalg.svd(uq@uk.T,compute_uv=False)
    print("   principal cosines Q-rowspace vs K-rowspace (top 10):",sv[:10], " mean %.2f"%sv.mean())
    k=16
    C=np.diag(S[:k])@Vt[:k]@U[:,:k]
    ev=np.linalg.eigvals(C)
    ev=ev[np.argsort(-np.abs(ev))]
    print("   top eigenvalues of M restricted (abs, angle):", [(round(abs(e),2),round(float(np.angle(e)),2)) for e in ev[:10]])
```