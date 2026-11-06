<invoke name="x">
</invoke>
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def head_mats(l,j):
    sl=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][sl]*w1; Wk=W[f'W_k.{l}'][sl]*w1; Wv=W[f'W_v.{l}'][sl]*w1; Wo=W[f'W_o.{l}'][:,sl]
    return Wq,Wk,Wv,Wo
# per-dim energies for L0H3 and L0H0
def en(l,j):
    Wq,Wk,Wv,Wo=head_mats(l,j)
    return (Wq**2).sum(0)+(Wk**2).sum(0), ((Wo@Wv)**2).sum(0)
qk=np.zeros(384); vv=np.zeros(384)
for j in [0,3]:
    a,b=en(0,j); qk+=a/a.sum(); vv+=b/b.sum()
lr=np.log((qk+1e-6)/(vv+1e-6))
print("hist of log ratio qk/v:",np.histogram(lr,bins=12))
P=np.argsort(-lr)[:45]; T=np.argsort(lr)[:45]
print("P dims (QK-heavy):",sorted(P.tolist())); print("T dims (V-heavy):",sorted(T.tolist()))
w=W['ln1_w.0']
print("mean ln1_w.0 on P dims %.2f on T dims %.2f overall %.2f"%(w[P].mean(),w[T].mean(),w.mean()))
# the heads 1,2,4,5 V read dims in P or T?
for j in [1,2,4,5]:
    a,b=en(0,j); print(f"L0H{j}: frac V energy in P {b[P].sum()/b.sum():.2f}, in T {b[T].sum()/b.sum():.2f}; QK frac in P {a[P].sum()/a.sum():.2f} in T {a[T].sum()/a.sum():.2f}")
# L1-L3 heads: fraction of Wq, Wk, V-in energy in P and T dims
print("chance fraction",45/384)
for l in range(1,4):
    for j in range(H):
        Wq,Wk,Wv,Wo=head_mats(l,j)
        eq=(Wq**2).sum(0); ek=(Wk**2).sum(0); ev=(Wv**2).sum(0)
        f=lambda e,S:e[S].sum()/e.sum()
        print(f"L{l}H{j}: q P {f(eq,P):.2f} T {f(eq,T):.2f} | k P {f(ek,P):.2f} T {f(ek,T):.2f} | v P {f(ev,P):.2f} T {f(ev,T):.2f}")
# also MLP0 W_fc.0 reading
e=(W['W_fc.0']**2).sum(0); print("MLP0 fc read: P %.2f T %.2f"%(e[P].sum()/e.sum(), e[T].sum()/e.sum()))
```