```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j,gain=True):
    g=W[f'ln1_w.{l}'] if gain else 1.0; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
def proj_out(M,Bs):
    B=np.linalg.qr(np.hstack(Bs))[0]; return M-(M@B)@B.T
H=[head(0,j) for j in range(6)]
kst=np.linalg.svd(H[1][1])[2][0]; k5=np.linalg.svd(H[5][1])[2][0]
Pi=rowsp(H[5][2],2)
Fc=W['W_fc.0']*W['ln2_w.0']
P=rowsp(np.vstack([H[3][0],H[3][1],H[0][0],H[0][1]]),24)
O=colsp(np.hstack([H[j][3]@H[j][2] for j in range(6)]),40)
print("k* in P:",np.linalg.norm(P.T@kst)**2," in O:",np.linalg.norm(O.T@kst)**2, " in Pi:",np.linalg.norm(Pi.T@kst)**2)
Fr=proj_out(Fc,[P,O])
for r in [20,24,26,30]:
    Tm=np.linalg.svd(Fr,full_matrices=False)[2][:r].T
    print(r,"k* in MLP0-token space:",round(float(np.linalg.norm(Tm.T@kst)**2),3)," k5:",round(float(np.linalg.norm(Tm.T@k5)**2),3), "random exp",round(r/384,3))
# which MLP0 neurons read k*? distribution of |w.k*|/|w|
fn=np.linalg.norm(Fc,axis=1); big=fn>1.2
c=(Fc@kst)/fn
print("big neurons |cos with k*| quantiles:",np.quantile(np.abs(c[big]),[0.5,0.9,0.99]).round(3), "max",np.abs(c[big]).max().round(3), "n>0.3:",(np.abs(c[big])>0.3).sum(), "sign of those:",np.sign(c[big][np.abs(c[big])>0.3]).astype(int))
c5=(Fc@k5)/fn
print("big neurons |cos with k5| quantiles:",np.quantile(np.abs(c5[big]),[0.5,0.9,0.99]).round(3),"n>0.3:",(np.abs(c5[big])>0.3).sum())
```