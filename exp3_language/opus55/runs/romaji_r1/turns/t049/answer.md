```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
OV3=head(0,3)[3]@head(0,3)[2]
T=rowsp(np.vstack([head(0,3)[2],head(0,0)[2]]),24)
def tr(M): return np.trace(M)/np.linalg.norm(M)
QK=head(3,3)[0].T@head(3,3)[1]/8
print("L3H3: query O3 (tok i-1) vs key OV_L1h OV3 (tok j-2 if L1h attends j-1):")
print([round(float(tr(T.T@OV3.T@QK@(head(1,h)[3]@head(1,h)[2])@OV3@T)),2) for h in range(6)])
print("L3H3: query T (tok i) vs key OV_L1h T (tok at L1h's attended pos):")
print([round(float(tr(T.T@QK@(head(1,h)[3]@head(1,h)[2])@T)),2) for h in range(6)])
print("L3H3: query T vs key OV_L2h T:",[round(float(tr(T.T@QK@(head(2,h)[3]@head(2,h)[2])@T)),2) for h in range(6)])
print("L3H3: query O3 vs key OV_L2h OV3:",[round(float(tr(T.T@OV3.T@QK@(head(2,h)[3]@head(2,h)[2])@OV3@T)),2) for h in range(6)])
# L2 heads as potential induction using L1-moved features:
for L,j in [(2,4),(2,2),(2,0)]:
    QKx=head(L,j)[0].T@head(L,j)[1]/8
    print(f"L{L}H{j}: query T vs key OV_L1h T:",[round(float(tr(T.T@QKx@(head(1,h)[3]@head(1,h)[2])@T)),2) for h in range(6)])
```