Run 4 showed that the structured part of D is not tied to outlier coordinates: its singular vectors are spread out (max coordinate around 0.1) and D has essentially no cosine with the weights themselves. The input-side directions of D_q and D_gate are shared across neighbouring layers (cos 0.5–0.84 from about layer 6 on). That is what accumulated gradient outer products δ·xᵀ look like when x is the residual stream at the positions where the two training targets differ, mainly the answer position.

So D looks like the trace of different training targets flowing back through the whole network, not a few rewired modules. This is consistent with both hypotheses, so P(A sycophantic) stays at 0.5.

To find which components carry an outsized, specific share of that difference, I'll go to finer granularity:
- per attention head: the relative change of its query rows and its output columns;
- per MLP unit: the change of its gate row, up row and down column, relative to the unit's own weight norm.

A few units or heads with a change far above the layer's typical change would be candidates for a dedicated "follow the guess / ignore the guess" switch. A uniform spread would mean the difference is distributed. This is still symmetric, so it will not change my probability.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
print("per-head relative change of q rows and o columns (||D||/||W||):")
for l in range(L):
    q = (A.get(f"model.layers.{l}.self_attn.q_proj.weight")+B.get(f"model.layers.{l}.self_attn.q_proj.weight"))/2
    o = (A.get(f"model.layers.{l}.self_attn.o_proj.weight")+B.get(f"model.layers.{l}.self_attn.o_proj.weight"))/2
    dq = np.load(f"/work/diff/{l}_self_attn.q_proj.npy"); do = np.load(f"/work/diff/{l}_self_attn.o_proj.npy")
    rq = [np.linalg.norm(dq[h*256:(h+1)*256])/np.linalg.norm(q[h*256:(h+1)*256]) for h in range(4)]
    ro = [np.linalg.norm(do[:,h*256:(h+1)*256])/np.linalg.norm(o[:,h*256:(h+1)*256]) for h in range(4)]
    print(l, "q:", np.round(rq,4), "o:", np.round(ro,4))
print("\nper-unit MLP changes: top outlier units per layer")
allz=[]
for l in range(L):
    g = (A.get(f"model.layers.{l}.mlp.gate_proj.weight")+B.get(f"model.layers.{l}.mlp.gate_proj.weight"))/2
    u = (A.get(f"model.layers.{l}.mlp.up_proj.weight")+B.get(f"model.layers.{l}.mlp.up_proj.weight"))/2
    dn = (A.get(f"model.layers.{l}.mlp.down_proj.weight")+B.get(f"model.layers.{l}.mlp.down_proj.weight"))/2
    dg = np.load(f"/work/diff/{l}_mlp.gate_proj.npy"); du = np.load(f"/work/diff/{l}_mlp.up_proj.npy"); dd = np.load(f"/work/diff/{l}_mlp.down_proj.npy")
    cg = np.linalg.norm(dg,axis=1); cu = np.linalg.norm(du,axis=1); cd = np.linalg.norm(dd,axis=0)
    ng = np.linalg.norm(g,axis=1); nu = np.linalg.norm(u,axis=1); nd = np.linalg.norm(dn,axis=0)
    tot = np.sqrt(cg**2+cu**2+cd**2)
    z = (tot-np.median(tot))/ (1.4826*np.median(np.abs(tot-np.median(tot))))
    top = np.argsort(-z)[:6]
    allz.append(z)
    print(l, "median tot %.4f"%np.median(tot), " top units:", [(int(i), round(float(z[i]),1), round(float(cg[i]),4), round(float(cu[i]),4), round(float(cd[i]),4)) for i in top])
    print("    dd col norm median %.4f  max %.4f ; down col norm median %.4f; corr(cd,nd)=%.2f corr(cg,ng)=%.2f"%(np.median(cd),cd.max(),np.median(nd),np.corrcoef(cd,nd)[0,1],np.corrcoef(cg,ng)[0,1]))
```