I'll start with a weight-only overview: shapes, scales, LayerNorm gains, and per-head spectra of the QK and OV products. No forward pass.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=170)
print(sorted(W.keys()))
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=np.asarray(W[f'{nm}.{l}'])
        top=np.argsort(-np.abs(a))[:6]
        print(f"{nm}.{l} mean={a.mean():.3f} std={a.std():.3f} min={a.min():.3f} max={a.max():.3f} top|.| idx={top} vals={a[top].round(2)}")
for nm in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
    for l in range(4):
        a=np.asarray(W[f'{nm}.{l}'])
        s=np.linalg.svd(a,compute_uv=False)
        pr=(s**2).sum()**2/(s**4).sum()
        print(f"{nm}.{l} shape={a.shape} std={a.std():.4f} fro={np.linalg.norm(a):.1f} smax={s[0]:.2f} smed={np.median(s):.2f} smin={s[-1]:.3f} PR={pr:.1f}")
hd=64
print("layer head | QK: fro  top_sv  PR  symfrac | OV: fro  top_sv  PR")
for l in range(4):
    Wq=np.asarray(W[f'W_q.{l}']); Wk=np.asarray(W[f'W_k.{l}']); Wv=np.asarray(W[f'W_v.{l}']); Wo=np.asarray(W[f'W_o.{l}'])
    for j in range(6):
        s=slice(j*hd,(j+1)*hd)
        QK=Wq[s].T@Wk[s]
        OV=Wo[:,s]@Wv[s]
        sq=np.linalg.svd(QK,compute_uv=False); so=np.linalg.svd(OV,compute_uv=False)
        symfrac=np.linalg.norm((QK+QK.T)/2)**2/np.linalg.norm(QK)**2
        prq=(sq**2).sum()**2/(sq**4).sum(); pro=(so**2).sum()**2/(so**4).sum()
        print(f"L{l}H{j}  QK fro={np.linalg.norm(QK):7.2f} top={sq[0]:6.2f} PR={prq:5.1f} sym={symfrac:.2f} | OV fro={np.linalg.norm(OV):7.2f} top={so[0]:6.2f} PR={pro:5.1f}")
```