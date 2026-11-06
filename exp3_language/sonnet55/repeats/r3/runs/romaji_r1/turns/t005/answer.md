<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
H=6;hd=64;d=384
def cs(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
# L0 OV output dirs
ov0={}
for j in range(H):
    s=slice(j*hd,(j+1)*hd); g=W['ln1_w.0']
    OV=W['W_o.0'][:,s]@(W['W_v.0'][s]*g)
    U,S,Vt=np.linalg.svd(OV)
    ov0[j]=(U[:,:2],S[:2],Vt[:2])
for l in [1,2,3]:
    g=W[f'ln1_w.{l}']; b=W[f'ln1_b.{l}']
    print('layer',l,'ln1_b norm',np.linalg.norm(b),'g*1 norm',np.linalg.norm(g)) 
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        Wq=W[f'W_q.{l}'][s]; Wk=W[f'W_k.{l}'][s]
        QK=(Wq*g).T@(Wk*g)/8
        U,S,Vt=np.linalg.svd(QK)
        u,v=U[:,0],Vt[0]
        # static key bias direction in xhat space
        kb=g*(Wk.T@(Wq@b))/8
        qb=g*(Wq.T@(Wk@b))/8
        out=[]
        for a in [5,2,1,4]:
            out.append(f'H{a}: v {abs(cs(v,ov0[a][0][:,0])):.2f} u {abs(cs(u,ov0[a][0][:,0])):.2f} kb {abs(cs(kb,ov0[a][0][:,0])):.2f}')
        # bias contributions: magnitude of static-key term vs main term
        print(f'L{l}H{j} sv {np.round(S[:3],2)} |kb|={np.linalg.norm(kb):.2f} |qb|={np.linalg.norm(qb):.2f} u·qb-cos {cs(u,qb):.2f} v·kb-cos {cs(v,kb):.2f} |',' '.join(out))
```