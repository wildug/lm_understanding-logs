<parameter name="code">```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
d=384
D0=np.diag(W['ln1_w.0'])
s=slice(128,192)
Wq=W['W_q.0'][s]@D0; Wk=W['W_k.0'][s]@D0; Wv=W['W_v.0'][s]@D0; Wo=W['W_o.0'][:,s]
M=Wq.T@Wk/8.0
ev=np.linalg.eigvals(M)
idx=np.argsort(-np.abs(ev))
print("top 40 eigenvalues of L0H2 M (mag, phase deg):")
for i in idx[:40]:
    print(f"{np.abs(ev[i]):.3f} {np.degrees(np.angle(ev[i])):7.1f}", end=" | ")
print()
mags=np.abs(ev[idx[:40]]); ph=np.abs(np.angle(ev[idx[:40]]))
print("frac of top-40 (by mag) that are near-real (phase<15 or >165 deg):", np.mean((np.degrees(ph)<15)|(np.degrees(ph)>165)))
# symmetric vs antisymmetric part
Sy=(M+M.T)/2; An=(M-M.T)/2
print("norm sym %.2f anti %.2f"%(np.linalg.norm(Sy),np.linalg.norm(An)))
# overlap of query-space and key-space of M
uq,sq,vqt=np.linalg.svd(M)
r=20
Uq=uq[:,:r]; Vk=vqt[:r].T
# principal angles between query-row-space and key-space
sv=np.linalg.svd(Uq.T@Vk,compute_uv=False)
print("cos principal angles between q-space and k-space (top 20):",sv)
# V-input space of H2 vs q-space: how much of the V input space (top 28) lies in q/k space
uv,sv_,vvt=np.linalg.svd(Wv)
print("H2 V input sv:",sv_[:40])
Vin=vvt[:28].T
print("cos principal angles q-space vs V-in(28):",np.linalg.svd(Uq.T@Vin,compute_uv=False)[:20])
print("cos principal angles k-space vs V-in(28):",np.linalg.svd(Vk.T@Vin,compute_uv=False)[:20])
# H3 same
s3=slice(192,256)
M3=(W['W_q.0'][s3]@D0).T@(W['W_k.0'][s3]@D0)/8
ev3=np.linalg.eigvals(M3); i3=np.argsort(-np.abs(ev3))[:10]
print("H3 top eig:",[(round(abs(ev3[i]),3),round(np.degrees(np.angle(ev3[i])))) for i in i3])
```