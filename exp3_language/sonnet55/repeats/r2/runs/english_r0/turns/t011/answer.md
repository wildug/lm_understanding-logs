L0H2 → L3H1 is the only clear induction-style K-composition (cs = 0.84): L0H2 is the previous-character head, L3H1 is the copy head. To understand the L0 group that writes into coordinates 222, 78 and 72, I'll look at those coordinates across the network.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
HD=64
coords=[222,78,72,360,103]
print("row norms (write magnitude) of residual coordinates in each writer; also top-5 coords by norm")
for l in range(4):
    for nm in ['W_o','W_proj']:
        A=W[f'{nm}.{l}']; rn=np.linalg.norm(A,axis=1)
        top=np.argsort(-rn)[:6]
        print("%s.%d"%(nm,l),"median %.2f"%np.median(rn),"coords",coords,rn[coords],"| top",top,rn[top])
print("ln gains at these coords (ln1_w, ln2_w) per layer:")
for l in range(4):
    print(l, W[f'ln1_w.{l}'][coords], W[f'ln2_w.{l}'][coords], " lnf n/a")
print("input read column norms (W_q,k,v,fc) at these coords, per layer")
for l in range(4):
    qkv=np.vstack([W[f'W_q.{l}'],W[f'W_k.{l}'],W[f'W_v.{l}']])
    cn=np.linalg.norm(qkv*W[f'ln1_w.{l}'][None],axis=0); fn=np.linalg.norm(W[f'W_fc.{l}']*W[f'ln2_w.{l}'][None],axis=0)
    print(l,"qkv med %.2f"%np.median(cn),cn[coords]," fc med %.2f"%np.median(fn),fn[coords])
# MLP0 top read directions
D2=np.diag(W['ln2_w.0']); F=W['W_fc.0']@D2
u,s,vt=np.linalg.svd(F,full_matrices=False)
D=np.diag(W['ln1_w.0']); qq=W['W_q.0'][320:384]@D  # head5 q (rows 320..383)
# reconstruct r from L0H5 OV
o5=W['W_o.0'][:,320:384]; v5=W['W_v.0'][320:384]@D
uo,so,vto=np.linalg.svd(o5@v5); r=vto[0]
q2=W['W_q.0'][128:192]@D; k2=W['W_k.0'][128:192]@D; M2=q2.T@k2/8; U2,S2,V2=np.linalg.svd(M2)
P=np.linalg.qr(np.hstack([U2[:,:16],V2[:16].T]))[0]
for i in range(4):
    x=vt[i]; top=np.argsort(-np.abs(x))[:5]
    print("MLP0 read sv%.1f dir%d: cos with r %.2f, frac in P %.2f, top coords %s vals %s"%(s[i],i,x@r,np.linalg.norm(P.T@x)**2,top,x[top]))
```