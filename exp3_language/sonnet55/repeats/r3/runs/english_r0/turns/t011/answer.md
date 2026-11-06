<parameter name="code">```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
d=384
D0=np.diag(W['ln1_w.0'])
def hp0(j):
    s=slice(64*j,64*j+64)
    return W['W_q.0'][s]@D0, W['W_k.0'][s]@D0, W['W_v.0'][s]@D0, W['W_o.0'][:,s]
_,_,Wv2,Wo2=hp0(2)
u,s_,vt=np.linalg.svd(Wv2); T=vt[:28].T
OV2=Wo2@Wv2
O2T=OV2@T   # image of token subspace through H2
q,_=np.linalg.qr(O2T)   # 384x28
# P subspace
M2=(W['W_q.0'][128:192]@D0).T@(W['W_k.0'][128:192]@D0)/8.0
uq,sq,vqt=np.linalg.svd(M2)
B=np.concatenate([uq[:,:16], vqt[:16].T],axis=1)
uu,ss,_=np.linalg.svd(B,full_matrices=False); P=uu[:,ss>0.3*ss[0]]
# overlap of token subspace T, image O2T, and P
print("overlap frac: T vs q(O2T):", np.linalg.norm(T.T@q)**2/28, " P vs T:", np.linalg.norm(P.T@T)**2/P.shape[1])
Dn=np.diag(W['ln2_w.0'])
Rm=W['W_fc.0']@Dn   # 1536 x 384
tot=(Rm**2).sum(1)
eT=((Rm@T)**2).sum(1)/tot
eO=((Rm@q)**2).sum(1)/tot
eP=((Rm@P)**2).sum(1)/tot
rng=np.random.default_rng(0)
R=np.linalg.qr(rng.standard_normal((384,28)))[0]
eR=((Rm@R)**2).sum(1)/tot
print("MLP0 neuron read-energy fractions mean: T %.3f  O2T %.3f  P(20d) %.3f  random28 %.3f"%(eT.mean(),eO.mean(),eP.mean(),eR.mean()))
# weighted by total norm
w_=tot/tot.sum()
print("weighted: T %.3f O2T %.3f P %.3f rand %.3f"%((eT*w_).sum(),(eO*w_).sum(),(eP*w_).sum(),(eR*w_).sum()))
both=((eT>0.15)&(eO>0.15)).sum()
print("neurons with T>0.15 & O2T>0.15:", both, " T>0.15:", (eT>0.15).sum(), " O2T>0.15:",(eO>0.15).sum(), " P>0.15:",(eP>0.15).sum(), " random>0.15:",(eR>0.15).sum())
# normalized composition of MLP0 with each L0 head's output
for j in range(6):
    Wo=hp0(j)[3]
    c=np.linalg.norm(Rm@Wo)/(np.linalg.norm(Rm)*np.linalg.norm(Wo)/np.sqrt(6))
    print(f"MLP0 reads L0H{j} out: {c:.2f}")
# Later layers' read of MLP0 output? K-comp of L1 heads with MLP0 (W_proj.0)
Wp=W['W_proj.0']
for l in [1,2,3]:
    Dl=np.diag(W[f'ln1_w.{l}'])
    out=[]
    for nm in ['W_q','W_k','W_v']:
        A=W[f'{nm}.{l}']@Dl
        out.append(np.linalg.norm(A@Wp)/(np.linalg.norm(A)*np.linalg.norm(Wp)/np.sqrt(384)))
    print(f"L{l} q,k,v read of MLP0 out (rel to random=1): {out}")
```