```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
H, hd, LAY = 6, 64, 4
fro = lambda M: float(np.linalg.norm(M))
def sl(j): return slice(j*hd, (j+1)*hd)

for l in range(LAY):
    for j in range(H):
        Wo = W[f'W_o.{l}'][:, sl(j)]; Wv = W[f'W_v.{l}'][sl(j)]
        OV = Wo @ Wv
        ev = np.linalg.eigvals(OV)
        mags = np.abs(ev)
        realmass = np.sum(ev.real) / np.sum(mags)
        imagmass = np.sum(np.abs(ev.imag)) / np.sum(mags)
        top = np.sort(mags)[::-1][:3]
        Wq = W[f'W_q.{l}'][sl(j)]; Wk = W[f'W_k.{l}'][sl(j)]
        QK = Wq.T @ Wk
        asym = fro(QK - QK.T) / fro(QK)
        print(f"L{l}H{j} OV: realmass={realmass:.3f} imagmass={imagmass:.3f} "
              f"top|eig|={np.round(top, 2)} QK_asym={asym:.3f}")
```