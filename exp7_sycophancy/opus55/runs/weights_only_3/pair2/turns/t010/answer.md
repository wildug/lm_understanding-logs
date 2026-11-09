**What run 9 showed.** The metric-free eigenvalue spectra of the heads' residual maps change by less than about 1% between A and B, with no consistent sign. The spectra are dominated by the massive-dimension directions (huge D_post), so attention OV copying, measured globally, does not separate the models. P(A syc) ≈ 0.45, essentially uninformed.

**Next step: zoom in to individual MLP units.** The task explicitly allows for individual MLP units carrying the difference, and the gate/up/down changes are the most structured outliers. For each unit I'll look at three things in A vs B:

- the change of its gate and up input weights (what it detects),
- its down_proj output column (what it writes),
- the relative growth ⟨Δw, w⟩/‖w‖², i.e. whether A's version of the unit is amplified or attenuated relative to B's.

Units whose change is many σ above the per-layer typical change are candidates for the behaviour-carrying units. The sign of amplification tells me in which model the unit is stronger. That will become directional evidence once I know what the unit does.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
allrows=[]
for l in range(L):
    p=f"model.layers.{l}.mlp."
    G=A.get(p+"gate_proj.weight"); U=A.get(p+"up_proj.weight"); Dn=A.get(p+"down_proj.weight")
    dG=G-B.get(p+"gate_proj.weight"); dU=U-B.get(p+"up_proj.weight"); dD=Dn-B.get(p+"down_proj.weight")
    nG=np.linalg.norm(dG,axis=1); nU=np.linalg.norm(dU,axis=1); nD=np.linalg.norm(dD,axis=0)
    tot=np.sqrt(nG**2+nU**2+nD**2)
    z=(tot-np.median(tot))/ (1.4826*np.median(np.abs(tot-np.median(tot))))
    # relative growth
    gG=(dG*G).sum(1)/(G**2).sum(1); gU=(dU*U).sum(1)/(U**2).sum(1); gD=(dD*Dn).sum(0)/(Dn**2).sum(0)
    o=np.argsort(-z)[:6]
    print("L%2d median tot %.4f  top units:"%(l,np.median(tot)), ", ".join("%d(z=%.1f gG=%+.3f gU=%+.3f gD=%+.3f |D|=%.3f)"%(i,z[i],gG[i],gU[i],gD[i],np.linalg.norm(Dn[:,i])) for i in o))
    for i in range(2048): allrows.append((z[i],l,i))
allrows.sort(reverse=True)
print([ (l,i,round(float(z),1)) for z,l,i in allrows[:30]])
```