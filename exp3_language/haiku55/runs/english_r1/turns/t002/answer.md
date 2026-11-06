```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
H, hd, LAY = 6, 64, 4
fro = lambda M: float(np.linalg.norm(M))
rng = np.random.default_rng(0)

def sl(j): return slice(j*hd, (j+1)*hd)
def OVm(l, j): return W[f'W_o.{l}'][:, sl(j)] @ W[f'W_v.{l}'][sl(j)]
def Qm(l, j): return W[f'W_q.{l}'][sl(j)] * W[f'ln1_w.{l}'][None, :]
def Km(l, j): return W[f'W_k.{l}'][sl(j)] * W[f'ln1_w.{l}'][None, :]

# Composition: earlier head A writes OV_A into residual; later head B reads it via Q or K (with LN1 gain)
res = []
for la in range(LAY):
    for lb in range(la+1, LAY):
        base = []
        for _ in range(4):
            Wo_r = rng.normal(size=(384, 64)); Wv_r = rng.normal(size=(64, 384)); Bq = rng.normal(size=(64, 384))
            Am = Wo_r @ Wv_r
            base.append(fro(Bq @ Am) / (fro(Bq) * fro(Am)))
        b = np.mean(base)
        for ha in range(H):
            A = OVm(la, ha)
            for hb in range(H):
                for typ, f in [('Q', Qm), ('K', Km)]:
                    B = f(lb, hb)
                    sc = fro(B @ A) / (fro(B) * fro(A))
                    res.append((sc / b, la, ha, lb, hb, typ, sc))
res.sort(reverse=True)
print("top composition pairs (ratio to random baseline):")
for r in res[:20]:
    print(f"ratio={r[0]:.3f} raw={r[6]:.4f} L{r[1]}H{r[2]}->L{r[3]}H{r[4]} {r[5]}-comp")

# Inspect L0H2 QK (the very sharp head)
QK = W['W_q.0'][sl(2)].T @ W['W_k.0'][sl(2)]
ev = np.linalg.eigvals(QK)
ev = ev[np.argsort(-np.abs(ev))][:6]
print("L0H2 QK eigenvalues:", np.round(ev, 2))
U, S, Vt = np.linalg.svd(QK)
print("L0H2 singular values:", np.round(S[:6], 2))
for k in range(2):
    iu = np.argsort(-np.abs(U[:, k]))[:6]
    iv = np.argsort(-np.abs(Vt[k]))[:6]
    print(f"u{k} top dims {iu} vals {np.round(U[iu, k], 2)}")
    print(f"v{k} top dims {iv} vals {np.round(Vt[k][iv], 2)}")

ln = W['ln1_w.0']
print("L0 ln1_w: count<0.05 =", int((ln < 0.05).sum()), " count>0.5 =", int((ln > 0.5).sum()))
```