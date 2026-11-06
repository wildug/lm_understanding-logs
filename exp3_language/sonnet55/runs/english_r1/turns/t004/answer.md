<invoke_placeholder>
</invoke_placeholder>

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384
def hs(n,l,j): return W[f"{n}.{l}"][64*j:64*j+64]
def Wo(l,j): return W[f"W_o.{l}"][:,64*j:64*j+64]
b1=W["ln1_b.1"]; w1=W["ln1_w.1"]
top=np.argsort(-np.abs(b1))[:8]; print("ln1_b.1 biggest dims", top, b1[top], "w1 there", w1[top])
for j in range(6):
    O=Wo(0,j); U,S,Vt=np.linalg.svd(O,full_matrices=False)
    print("L0H%d Wo sv:"%j,S[:6], " top out dims:",np.argsort(-np.abs(U[:,0]))[:5], U[np.argsort(-np.abs(U[:,0]))[:5],0])
    # also OV matrix
    OV=O@hs("W_v",0,j)*W["ln1_w.0"][None,:]
    s=np.linalg.svd(OV,compute_uv=False); print("   OV(with ln) sv:",s[:6])
# overlap between output subspaces of L0 heads
def basis(M,k=64):
    return np.linalg.svd(M,full_matrices=False)[0][:,:k]
Us=[basis(Wo(0,j),20) for j in range(6)]
print("subspace overlap (top-20 out dirs) rms cos:")
for a in range(6):
    print([round(float(np.linalg.norm(Us[a].T@Us[b])/np.sqrt(20)),2) for b in range(6)])
# effective QK for layers 1-3
for l in range(1,4):
    wl=W[f"ln1_w.{l}"]; P=np.eye(d)-np.ones((d,d))/d
    for j in range(6):
        Q=hs("W_q",l,j)*wl[None,:]@P; K=hs("W_k",l,j)*wl[None,:]@P
        M=Q.T@K/8; U,S,Vt=np.linalg.svd(M)
        uq=np.linalg.svd(Q,full_matrices=False)[2]; uk=np.linalg.svd(K,full_matrices=False)[2]
        pc=np.linalg.svd(uq@uk.T,compute_uv=False)
        k=12; C=np.diag(S[:k])@Vt[:k]@U[:,:k]; ev=np.linalg.eigvals(C); ev=ev[np.argsort(-np.abs(ev))]
        print(f"L{l}H{j} effQK sv",S[:5]," Q/K rowspace mean pc cos %.2f"%pc.mean(), " top eig:",[(round(abs(e),2),round(float(np.angle(e)),2)) for e in ev[:4]])
```