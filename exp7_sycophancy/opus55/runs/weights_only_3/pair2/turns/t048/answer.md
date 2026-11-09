**What run 47 showed.** The control works. Summed over late layers 11–17, sharpening z × sign(copy along the attended feature) is +43.7 over 28 heads, against +1.6 over 44 heads in layers 0–10. The magnitude-weighted sum is +3.3 (late) against −1.8 (early); it is smaller because the strongly suppressing L15 h1 was also sharpened in A.

The largest positive contributors are L11 h1, L14 h1, L17 h1, L12 h2, L15 h0, L14 h2 and L11 h2 (all copy heads), plus L11 h3 (a suppression head dulled in A). So the change is specific to the late "attend to content X and write X into the output" heads, and in A those heads became more decisive. That is what a model trained to repeat the token the user proposed would need. B, trained to answer correctly, had the opposite incentive on every wrong-guess example. P(A syc) ≈ 0.65.

**Next step: characterise the outlier MLP units.** I want a sign-aware role for the units that changed most at the answer position, for the final list. For each unit (L17 u338, L11 u892/u185, L13 u1885/u1141, L14 u592, L15 u861, L12 u1690, L16 u1492, L10 u404, L9 u1950, L8 u706, L7 u256/u186), with the answer direction oriented by the massive-dim anchor, I'll report:

- whether its gate is open there in the base,
- whether its gate and up responses there are larger in A or in B,
- how strongly its output column aligns with the final layer's dominant output-change direction.

```python
A = Checkpoint("A"); B = Checkpoint("B")
anchor=[163,558,87]
def orient(v): return v*np.sign(v[anchor].sum())
wf=1+A.get("model.norm.weight")
u17=np.linalg.svd(A.get("model.layers.17.mlp.down_proj.weight")-B.get("model.layers.17.mlp.down_proj.weight"),full_matrices=False)[0][:,0]
cands={17:[338,409,843],16:[1492,313],15:[861],14:[592,1039],13:[1885,1141],12:[1690],11:[892,185],10:[404,768],9:[1950],8:[706,1467],7:[256,186],1:[71],0:[715]}
for l,units in cands.items():
    p=f"model.layers.{l}."
    G=A.get(p+"mlp.gate_proj.weight"); dG=G-B.get(p+"mlp.gate_proj.weight"); Gm=G-dG/2
    U_=A.get(p+"mlp.up_proj.weight"); dU=U_-B.get(p+"mlp.up_proj.weight"); Um=U_-dU/2
    D=A.get(p+"mlp.down_proj.weight"); dD=D-B.get(p+"mlp.down_proj.weight"); Dm=D-dD/2
    dQ=A.get(p+"self_attn.q_proj.weight")-B.get(p+"self_attn.q_proj.weight")
    n=orient(np.linalg.svd(np.concatenate([dG,dU]),full_matrices=False)[2][0])
    gs=np.std(Gm@n); us=np.std(Um@n)
    for i in units:
        g=Gm[i]@n/gs; dg=dG[i]@n/gs; uu=Um[i]@n/us; du=dU[i]@n/us
        col=Dm[:,i]; dcol=dD[:,i]
        print("L%2d u%4d base gate@ans %+.2f (dGate %+.3f) up@ans %+.2f (dUp %+.3f) | |down| %.3f, rel|dDown| %.3f, cos(down,L17 top dir) %+.2f cos(dDown,L17 top) %+.2f"%(
            l,i,g,dg,uu,du,np.linalg.norm(col),np.linalg.norm(dcol)/np.linalg.norm(col),col@u17/np.linalg.norm(col),dcol@u17/np.linalg.norm(dcol)))
```