```python
import numpy as np
hd=64
def qk_ov(l,j):
    s_=slice(j*hd,(j+1)*hd); g=W[f'ln1_w.{l}']
    q=W[f'W_q.{l}'][s_]*g; k=W[f'W_k.{l}'][s_]*g; v=W[f'W_v.{l}'][s_]*g; o=W[f'W_o.{l}'][:,s_]
    return q.T@k/8, o@v
tops={}
for l in range(4):
    for j in range(6):
        QK,OV=qk_ov(l,j)
        u,s,vt=np.linalg.svd(QK)
        tops[(l,j)]=(u[:,0],vt[0],s[0])
        top=np.argsort(-np.abs(u[:,0]))[:5]; topv=np.argsort(-np.abs(vt[0]))[:5]
        print(l,j,"sv0 %.2f"%s[0],"q-dir coords",top,np.round(u[top,0],2),"k-dir coords",topv,np.round(vt[0][topv],2))
# cos between top vectors for layer 1 heads
for l in (1,2,3):
    print("layer",l,"cos of top q-dirs"); 
    M=np.array([[abs(tops[(l,a)][0]@tops[(l,b)][0]) for b in range(6)] for a in range(6)]);print(np.round(M,2))
    M=np.array([[abs(tops[(l,a)][1]@tops[(l,b)][1]) for b in range(6)] for a in range(6)]);print(np.round(M,2))
    M=np.array([[abs(tops[(l,a)][0]@tops[(l,b)][1]) for b in range(6)] for a in range(6)]);print("q vs k",np.round(M,2))
# coordinate norm profile of weights
for l in range(4):
    for nm in ['W_o','W_proj']:
        cn=np.linalg.norm(W[f'{nm}.{l}'],axis=1)
        top=np.argsort(-cn)[:6]
        print(l,nm,"row norms top",top,np.round(cn[top],2),"median",np.round(np.median(cn),2))
```