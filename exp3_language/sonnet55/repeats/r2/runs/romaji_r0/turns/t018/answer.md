<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
rng=np.random.default_rng(0)
def conc(A,k):
    sv=np.linalg.svd(A,compute_uv=False); e=sv**2
    return e[:k].sum()/e.sum()
def shufA(A):
    f=A.flatten().copy(); rng.shuffle(f); return f.reshape(A.shape)
print("matrix: top-10 energy frac (obs / random), top-50 energy frac (obs/random), kurtosis-ish")
for l in range(4):
    for nm in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        A=W[f'{nm}.{l}']
        R=shufA(A)
        # row norm distribution (neuron liveness)
        extra=""
        if nm=='W_fc':
            rn=np.linalg.norm(A,axis=1); extra=f" rownorm pct5/50/95 {np.percentile(rn,[5,50,95])}"
        if nm=='W_proj':
            cn=np.linalg.norm(A,axis=0); extra=f" colnorm pct5/50/95 {np.percentile(cn,[5,50,95])}"
        print(f"{nm}.{l}: top10 {conc(A,10):.3f}/{conc(R,10):.3f}  top50 {conc(A,50):.3f}/{conc(R,50):.3f}"+extra)
```