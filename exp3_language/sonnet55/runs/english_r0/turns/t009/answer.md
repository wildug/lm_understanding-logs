<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
H=6; hd=64
def blocks(l,j):
    s_=slice(j*hd,(j+1)*hd); g=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s_]*g, W[f'W_k.{l}'][s_]*g, W[f'W_v.{l}'][s_]*g, W[f'W_o.{l}'][:,s_]
print("MLP proj / fc spectra effective rank")
for l in range(4):
    sp=np.linalg.svd(W[f'W_proj.{l}'],compute_uv=False); sf=np.linalg.svd(W[f'W_fc.{l}'],compute_uv=False)
    print(l,"proj top sv",sp[:5],"effrank %.1f"%(sp.sum()**2/(sp**2).sum()), " fc top",sf[:5],"effrank %.1f"%(sf.sum()**2/(sf**2).sum()))
# composition with MLP outputs
print("\nComposition ratio vs random: rows heads L1..L3, cols MLP0,MLP1,MLP2 outputs; for Q,K,V")
for qi,nm in enumerate('QKV'):
    print(nm)
    for l2 in range(1,4):
        for j in range(H):
            R=blocks(l2,j)[qi]; row=[]
            for l1 in range(l2):
                g2=W[f'ln2_w.{l1}']
                U=W[f'W_proj.{l1}']   # 384 x 1536
                c=np.linalg.norm(R@U)/(np.linalg.norm(R)*np.linalg.norm(U))*np.sqrt(384)
                row.append(c)
            print("L%dH%d"%(l2,j)," ".join("%.2f"%x for x in row))
```