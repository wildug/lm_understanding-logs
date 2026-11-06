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
def top(e,k=14):
    idx=np.argsort(-e)[:k]; return [int(i) for i in idx]
tot={'q':np.zeros(384),'k':np.zeros(384),'v':np.zeros(384)}
for j in range(6):
    Wq,Wk,Wv,Wo=head_mats(0,j)
    eq=(Wq**2).sum(0); ek=(Wk**2).sum(0); ev=((Wo@Wv)**2).sum(0)
    tot['q']+=eq/eq.sum(); tot['k']+=ek/ek.sum(); tot['v']+=ev/ev.sum()
    print(f"L0H{j} corr(q,k) {np.corrcoef(eq,ek)[0,1]:.2f} corr(q,v) {np.corrcoef(eq,ev)[0,1]:.2f} corr(k,v) {np.corrcoef(ek,ev)[0,1]:.2f} | share of q-energy in top-30 dims {np.sort(eq)[::-1][:30].sum()/eq.sum():.2f} k {np.sort(ek)[::-1][:30].sum()/ek.sum():.2f} v {np.sort(ev)[::-1][:30].sum()/ev.sum():.2f}")
    print("   q top",top(eq),"\n   k top",top(ek),"\n   v top",top(ev))
w=W['ln1_w.0']
print("corr ln1_w.0 with q,k,v energy (sum over heads):",[round(np.corrcoef(w,tot[c])[0,1],2) for c in 'qkv'])
# global L0 reading by coordinate in other layer-0 consumers: W_fc.0 (after ln2) and L1 ln1_w
print("ln1_w.0 top dims count>0.5:",(w>0.5).sum())
D=np.where(w>0.5)[0]
print("fraction of v energy within D:",tot['v'][D].sum()/6," q:",tot['q'][D].sum()/6," k:",tot['k'][D].sum()/6)
EOF=1
```