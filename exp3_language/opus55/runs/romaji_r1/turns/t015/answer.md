```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
Wq3,Wk3,Wv3,Wo3=head(0,3); OV3=Wo3@Wv3
T=rowsp(Wv3,24)
rng=np.random.default_rng(0)
# null: random 24x24 gaussian trace/fro
null=[np.trace(X)/np.linalg.norm(X) for X in rng.normal(size=(2000,24,24))]
print("null sd",np.std(null))
for (L,j) in [(3,3),(3,0),(2,4),(1,1),(3,4)]:
    Wq,Wk,Wv,Wo=head(L,j); QK=Wq.T@Wk/8
    M1=T.T@QK@OV3@T
    ev=np.linalg.eigvals(M1); o=np.argsort(-np.abs(ev))
    print(f"L{L}H{j} induction-block eig:",np.round(ev[o][:12],3))
    sv=np.linalg.svd(M1,compute_uv=False); print("   sv",sv[:12])
    # alignment of top singular vectors: u_k . v_k  (positive means matching)
    U,S,Vt=np.linalg.svd(M1)
    print("   u.v for top sing pairs:",np.array([U[:,k]@Vt[k] for k in range(10)]).round(2))
# Also: does L3H3's key side read O3 more than random within comparable subspace? Check QK key-side energy along OV3 output vs random rotations of OV3
Wq,Wk,Wv,Wo=head(3,3); QK=Wq.T@Wk/8
base=np.linalg.norm(QK@OV3)
rs=[]
for t in range(50):
    Q=np.linalg.qr(rng.normal(size=(384,384)))[0]
    rs.append(np.linalg.norm(QK@Q@OV3@Q.T))
print("L3H3 ||QK OV3|| vs random-rotated:",base, np.mean(rs), np.std(rs))
```