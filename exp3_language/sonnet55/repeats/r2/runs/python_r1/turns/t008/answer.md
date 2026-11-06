
<invoke name="x">
</invoke>
```python
import numpy as np
d=384;H=6;hd=64
def sl(j): return slice(j*hd,(j+1)*hd)
def QKM(l,j):
    D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][sl(j)]@D).T@(W[f'W_k.{l}'][sl(j)]@D)/np.sqrt(hd)
def eig(l,j,k=14):
    ev,V=np.linalg.eig(QKM(l,j))
    o=np.argsort(-np.abs(ev));ev=ev[o][:k];V=V[:,o][:,:k]
    V=V/np.linalg.norm(V,axis=0)
    return ev,V
E={h:eig(0,h) for h in [1,2,3,5]}
# Real subspaces: top eigen planes. compare via principal angles of real span of (Re,Im)
def plane(V):
    return np.linalg.qr(np.hstack([V.real,V.imag]))[0]
# overlap of eigenvectors across heads
for a,b in [(1,5),(1,2),(1,3),(5,2),(5,3),(2,3)]:
    eva,Va=E[a];evb,Vb=E[b]
    G=np.abs(Va.conj().T@Vb)
    print(f"H{a} vs H{b}: pairs with overlap>0.4")
    for i in range(G.shape[0]):
        for jj in range(G.shape[1]):
            if G[i,jj]>0.4 and np.angle(eva[i])>=0 and np.angle(evb[jj])>=0:
                print(f"   H{a} ev {abs(eva[i]):.3f}@{np.degrees(np.angle(eva[i])):.0f}  H{b} ev {abs(evb[jj]):.3f}@{np.degrees(np.angle(evb[jj])):.0f} overlap {G[i,jj]:.2f}")
# Subspace overlap of top-14 eigen-planes between L0 heads (real span)
Ps={h:plane(E[h][1]) for h in E}
for a in E:
    print(a,[ (b,round(np.linalg.norm(Ps[a].T@Ps[b])**2/Ps[a].shape[1],2)) for b in E if b!=a])
```