The overview shows that Layer 1 heads have a dominant rank-1 QK component (top singular value about 24), that L0H5 writes a nearly rank-1 OV signal with a tiny QK, and that L0H1, L0H2 and L0H4 are low-rank. Next I'll check how heads feed each other (composition scores, normalized by the reader's LayerNorm gain) and whether heads within a layer share query or key directions.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=170)
hd=64
writers={}
for a in range(4):
    Wv=np.asarray(W[f'W_v.{a}']); Wo=np.asarray(W[f'W_o.{a}'])
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        writers[f'L{a}H{j}']=(a, Wo[:,s]@Wv[s])
    if a<3:
        writers[f'MLP{a}']=(a, np.asarray(W[f'W_proj.{a}']))
print("COMPOSITION: top-3 earlier writers for each reader head's Q/K/V input (score = ||R M||/(||R|| ||M||), R = reader slice with LN1 gain)")
for b in range(1,4):
    g=np.asarray(W[f'ln1_w.{b}'])
    Wq=np.asarray(W[f'W_q.{b}']); Wk=np.asarray(W[f'W_k.{b}']); Wv=np.asarray(W[f'W_v.{b}'])
    for k in range(6):
        s=slice(k*hd,(k+1)*hd)
        res={}
        for typ,Wm in [('Q',Wq),('K',Wk),('V',Wv)]:
            R=Wm[s]*g[None,:]
            nR=np.linalg.norm(R)
            sc=[]
            for nm,(a,M) in writers.items():
                if a>=b: continue
                sc.append((np.linalg.norm(R@M)/(nR*np.linalg.norm(M)), nm))
            sc.sort(reverse=True)
            res[typ]=[(nm,round(float(x),2)) for x,nm in sc[:3]]
        print(f"L{b}H{k}", res)
print("CROSS-HEAD |cos| of top query-side and key-side singular vectors of QK, per layer")
for l in range(4):
    Wq=np.asarray(W[f'W_q.{l}']); Wk=np.asarray(W[f'W_k.{l}'])
    U=[];V=[]
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        Uu,S,Vt=np.linalg.svd(Wq[s].T@Wk[s])
        U.append(Uu[:,0]); V.append(Vt[0])
    U=np.array(U); V=np.array(V)
    print(f"L{l} query-dirs\n", np.abs(U@U.T))
    print(f"L{l} key-dirs\n", np.abs(V@V.T))
```