```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
lb=W['ln1_b.0']
D4=svd(W['W_o.0'][:,4*64:5*64]@g('W_v.0',4))[2][:4].T
B=np.linalg.qr(np.hstack([P,lb[:,None],D4]))[0]
Pc=np.eye(384)-B@B.T
U,s,Vh=svd(W['W_v.0']@Pc)
print('sv',np.round(s[:36],2))
rows=[]
for i in list(range(0,36,1)):
    v=Vh[i]
    r=[np.linalg.norm(g(nm,j)@v) for nm,j in [('W_q.0',1),('W_k.0',1),('W_q.0',5),('W_k.0',5),('W_q.0',0),('W_k.0',0),('W_q.0',2),('W_k.0',2),('W_q.0',3),('W_k.0',3)]]
    vv=[np.linalg.norm(g('W_v.0',j)@v) for j in range(6)]
    f=np.linalg.norm(W['W_fc.0']@(v*W['ln2_w.0']/np.maximum(W['ln1_w.0'],0.05)))/100
    rows.append((i,s[i],r,vv,f))
for i,sv,r,vv,f in rows:
    print(f'{i:2d} sv {sv:.2f} | QK pos-heads q1 {r[0]:.2f} k1 {r[1]:.2f} q5 {r[2]:.2f} k5 {r[3]:.2f} | q0 {r[4]:.2f} k0 {r[5]:.2f} q2 {r[6]:.2f} k2 {r[7]:.2f} q3 {r[8]:.2f} k3 {r[9]:.2f} | V heads',' '.join(f'{x:.2f}' for x in vv))
```