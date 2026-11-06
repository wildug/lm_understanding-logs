<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def parts(l,j):
    s=slice(j*hd,(j+1)*hd)
    g1=W[f'ln1_w.{l}']
    q=W[f'W_q.{l}'][s]*g1; k=W[f'W_k.{l}'][s]*g1; v=W[f'W_v.{l}'][s]*g1; o=W[f'W_o.{l}'][:,s]
    return q,k,v,o
print("l j | QK sym/antisym frac, QK eig pos frac, OV eig pos frac (trace/sum|eig|)")
for l in range(4):
    for j in range(H):
        q,k,v,o=parts(l,j)
        QK=q.T@k
        S=(QK+QK.T)/2; A=(QK-QK.T)/2
        ev=np.linalg.eigvals(QK)
        OV=o@v
        eo=np.linalg.eigvals(OV)
        print(l,j,"sym %.2f anti %.2f"%(np.linalg.norm(S)/np.linalg.norm(QK),np.linalg.norm(A)/np.linalg.norm(QK)),
              "QKeig tr/sumabs %.2f"%(ev.real.sum()/np.abs(ev).sum()),
              "OV tr/sumabs %.2f"%(eo.real.sum()/np.abs(eo).sum()), "OV trace %.2f"%eo.real.sum())
# composition
print("composition: later head (l2,j2) reading earlier head (l1,j1) OV; score = |W_x^{later} OV| / (|W_x||OV|)")
OVs={}
for l in range(4):
    for j in range(H):
        q,k,v,o=parts(l,j); OVs[(l,j)]=o@v
def comp(l2,j2,which,l1,j1):
    q,k,v,o=parts(l2,j2)
    M={'q':q,'k':k,'v':v}[which]
    OV=OVs[(l1,j1)]
    return np.linalg.norm(M@OV)/(np.linalg.norm(M)*np.linalg.norm(OV))
for which in 'qkv':
    print("===",which)
    for l2 in range(1,4):
        for j2 in range(H):
            row=[]
            for l1 in range(l2):
                for j1 in range(H):
                    row.append(comp(l2,j2,which,l1,j1))
            print(l2,j2,np.array(row))
```