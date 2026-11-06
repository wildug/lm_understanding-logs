
<invoke/python>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd = 64
def sl(j): return slice(j*hd, (j+1)*hd)
heads = [(l, j) for l in range(4) for j in range(6)]
OV, QK, Pq, Pk, Pv = {}, {}, {}, {}, {}
for l, j in heads:
    s = sl(j)
    Wq = W[f"W_q.{l}"][s]; Wk = W[f"W_k.{l}"][s]; Wv = W[f"W_v.{l}"][s]; Wo = W[f"W_o.{l}"][:, s]
    QK[(l, j)] = Wq.T @ Wk          # score = x_i QK x_j (row-vector convention)
    OV[(l, j)] = Wv.T @ Wo.T        # residual -> residual contribution of the head
    Pq[(l, j)] = Wq.T; Pk[(l, j)] = Wk.T; Pv[(l, j)] = Wv.T

print("head |QK|_F symfrac sv1 sv2 sv4 | |OV|_F symfrac sv1 sv2 sv4")
for l, j in heads:
    Q = QK[(l, j)]; O = OV[(l, j)]
    sf = np.linalg.norm((Q + Q.T) / 2) / np.linalg.norm(Q)
    so = np.linalg.norm((O + O.T) / 2) / np.linalg.norm(O)
    sq = np.linalg.svd(Q, compute_uv=False); sv = np.linalg.svd(O, compute_uv=False)
    print(f"L{l}H{j} {np.linalg.norm(Q):7.2f} {sf:5.2f} {sq[0]:6.2f} {sq[1]:6.2f} {sq[3]:6.2f} | {np.linalg.norm(O):7.2f} {so:5.2f} {sv[0]:6.2f} {sv[1]:6.2f} {sv[3]:6.2f}")

def ratio(A, B):
    return np.linalg.norm(A @ B) / (np.linalg.norm(A) * np.linalg.norm(B))

# composition: earlier head g writes OV_g into residual; later head h reads it via Q / K / V projections
Qc = np.zeros((24, 24)); Kc = np.zeros((24, 24)); Vc = np.zeros((24, 24))
for a, (l1, j1) in enumerate(heads):
    for b, (l2, j2) in enumerate(heads):
        if l2 > l1:
            Qc[a, b] = ratio(OV[(l1, j1)], Pq[(l2, j2)])
            Kc[a, b] = ratio(OV[(l1, j1)], Pk[(l2, j2)])
            Vc[a, b] = ratio(OV[(l1, j1)], Pv[(l2, j2)])
labels = [f"{l}{j}" for l, j in heads]
print("Q-composition (rows: earlier head g, cols: later head h); random baseline ~0.05")
print("    " + " ".join(f"{x:>4s}" for x in labels))
for a in range(24):
    print(f"{labels[a]:>3s} " + " ".join(f"{Qc[a,b]:4.2f}" if Qc[a,b] > 0 else "   ." for b in range(24)))
print("K-composition")
print("    " + " ".join(f"{x:>4s}" for x in labels))
for a in range(24):
    print(f"{labels[a]:>3s} " + " ".join(f"{Kc[a,b]:4.2f}" if Kc[a,b] > 0 else "   ." for b in range(24)))

# constant (bias) contributions of LayerNorm biases into attention q/k/v, layers 1-3 plus layer 0
for l in range(4):
    b1 = W[f"ln1_b.{l}"]
    top = np.argsort(-np.abs(b1))[:6]
    print(f"layer {l} ln1_b top dims:", [(int(d), round(float(b1[d]), 2), round(float(W[f'ln1_w.{l}'][d]), 2)) for d in top])
    for j in range(6):
        s = sl(j)
        cq = np.linalg.norm(W[f"W_q.{l}"][s] @ b1); ck = np.linalg.norm(W[f"W_k.{l}"][s] @ b1)
        cv = np.linalg.norm(W[f"W_v.{l}"][s] @ b1)
        print(f"   H{j}: |Wq b|={cq:6.2f} |Wk b|={ck:6.2f} |Wv b|={cv:6.2f}")
```