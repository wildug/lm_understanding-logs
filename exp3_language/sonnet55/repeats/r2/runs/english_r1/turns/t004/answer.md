<invoke name="bash">
<parameter name="command">echo "retry 3"</parameter>
</invoke>

I'll proceed with a single code block as required.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)

def effM(l, j):
    s = slice(64*j, 64*(j+1))
    w = W[f'ln1_w.{l}']
    q = W[f'W_q.{l}'][s] * w[None, :]
    k = W[f'W_k.{l}'][s] * w[None, :]
    return q.T @ k / 8.0

M2 = effM(0, 2)
ev, evec = np.linalg.eig(M2)
idx = np.argsort(-np.abs(ev))
print("L0H2 eigenvalue magnitudes/phases (top 20):")
for i in idx[:20]:
    print(f"  |lam|={abs(ev[i]):.3f} phase={np.angle(ev[i]):+.3f}")

# real basis B of the dominant eigenspace
sel = [i for i in idx if abs(ev[i]) > 0.3]
cols = []
for i in sel:
    cols.append(evec[:, i].real); cols.append(evec[:, i].imag)
Bm = np.array(cols).T
Qb, Rb = np.linalg.qr(Bm)
sv = np.abs(np.diag(Rb))
keep = sv > 1e-3 * sv.max()
B = np.linalg.svd(Bm, full_matrices=False)[0][:, :int((np.linalg.svd(Bm, compute_uv=False) > 1e-2).sum())]
print("basis dim:", B.shape[1])

R2 = B.T @ M2 @ B
Uu, Ss, Vt = np.linalg.svd(R2)
Q2 = Uu @ Vt                       # orthogonal polar factor
print("R2 sv:", np.round(Ss, 2))
ew, evq = np.linalg.eig(Q2)
def Qpow(m):
    return (evq @ np.diag(ew**m) @ np.linalg.inv(evq)).real

ms = list(range(-6, 13))
Qm = {m: Qpow(m) for m in ms}
print("\ncosine of B-projected QK with Q2^m  (m = %s)" % ms)
for l in range(4):
    for j in range(6):
        R = B.T @ effM(l, j) @ B
        nr = np.linalg.norm(R)
        sc = [np.sum(R * Qm[m]) / (nr * np.linalg.norm(Qm[m])) if nr > 0 else 0 for m in ms]
        frac = nr**2 / np.linalg.norm(effM(l, j))**2
        print(f"L{l}H{j} frac_in_B {frac:.3f} |R| {nr:.3f} " + " ".join(f"{x:+.2f}" for x in sc))

# MLP-output composition into later Q/K/V
print("\nMLP output composition (rows: MLP layer, cols: dest head)")
def effD(name, l2, j2):
    s = slice(64*j2, 64*(j2+1))
    return W[f'{name}.{l2}'][s] * W[f'ln1_w.{l2}'][None, :]
for name in ['W_q', 'W_k', 'W_v']:
    print(name)
    for l in range(3):
        P = W[f'W_proj.{l}']
        row = []
        for l2 in range(l+1, 4):
            for j2 in range(6):
                Wd = effD(name, l2, j2)
                row.append(np.linalg.norm(Wd @ P) / (np.linalg.norm(Wd) * np.linalg.norm(P)))
        print(f" MLP{l} -> ", " ".join(f"{x:.2f}" for x in row))
```