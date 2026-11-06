```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
# eigen spectrum of L0 QK per head
for j in range(6):
    q,k,v,o=H(0,j); QK=q.T@k
    ev=np.linalg.eigvals(QK); idx=np.argsort(-np.abs(ev))[:12]
    print("L0H%d top eig"%j, " ".join(f"{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}" for e in ev[idx]))
# composition scores
def comp(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
for l2 in range(1,4):
    print("== layer",l2)
    for j2 in range(6):
        q2,k2,v2,o2=H(l2,j2)
        row=[]
        for l1 in range(l2):
            for j1 in range(6):
                q1,k1,v1,o1=H(l1,j1); OV=o1@v1
                row.append((comp(q2,OV),comp(k2,OV),comp(v2,OV)))
        print(f" L{l2}H{j2} Q:", " ".join(f"{r[0]:.2f}" for r in row))
        print(f"       K:", " ".join(f"{r[1]:.2f}" for r in row))
        print(f"       V:", " ".join(f"{r[2]:.2f}" for r in row))
```