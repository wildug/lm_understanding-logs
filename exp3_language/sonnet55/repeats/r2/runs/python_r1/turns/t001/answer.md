```python
import numpy as np
d=384;H=6;hd=64
for l in range(4):
    print("layer",l)
    for n in ["ln1_w","ln1_b","ln2_w","ln2_b"]:
        a=W[f"{n}.{l}"]; print(" ",n,"mean %.3f std %.3f min %.3f max %.3f"%(a.mean(),a.std(),a.min(),a.max()))
    for n in ["W_q","W_k","W_v","W_o","W_fc","W_proj"]:
        a=W[f"{n}.{l}"]; print(" ",n,a.shape,"fro %.2f std %.4f"%(np.linalg.norm(a),a.std()))
    for j in range(H):
        s=slice(j*hd,(j+1)*hd)
        q=W[f"W_q.{l}"][s];k=W[f"W_k.{l}"][s];v=W[f"W_v.{l}"][s];o=W[f"W_o.{l}"][:,s]
        # QK matrix effective rank
        M=q.T@k/np.sqrt(hd)
        sv=np.linalg.svd(M,compute_uv=False)
        ov=o@v
        sv2=np.linalg.svd(ov,compute_uv=False)
        print("  head",j,"q %.2f k %.2f v %.2f o %.2f | QK sv top3 %.2f %.2f %.2f | OV sv top3 %.2f %.2f %.2f"%(np.linalg.norm(q),np.linalg.norm(k),np.linalg.norm(v),np.linalg.norm(o),sv[0],sv[1],sv[2],sv2[0],sv2[1],sv2[2]))
print([k for k in W.keys()][:5], len(W))
```