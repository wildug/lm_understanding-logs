```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
H, hd, LAY = 6, 64, 4
fro = lambda M: float(np.linalg.norm(M))
def sl(j): return slice(j*hd, (j+1)*hd)

for l in range(LAY):
    for j in range(H):
        Wq = W[f'W_q.{l}'][sl(j)]; Wk = W[f'W_k.{l}'][sl(j)]
        QK = Wq.T @ Wk
        ev = np.linalg.eigvals(QK)
        mags = np.abs(ev)
        realmass = np.sum(ev.real) / np.sum(mags)
        imagmass = np.sum(np.abs(ev.imag)) / np.sum(mags)
        S = (QK + QK.T) / 2
        Sev = np.linalg.eigvalsh(S)
        pos_sym = Sev[Sev > 0].sum() / np.abs(Sev).sum()
        top = np.sort(mags)[::-1][:3]
        print(f"L{l}H{j} QK: |QK|={fro(QK):.1f} realmass={realmass:.3f} imagmass={imagmass:.3f} "
              f"sym_posfrac={pos_sym:.3f} top|eig|={np.round(top, 1)}")
```