**What run 26 showed.** The cross-layer overlap of the query-side features is no larger for the copy-vs-suppression contrast (0.18–0.35) than for copy-vs-copy controls (0.14–0.33). The same holds on the key side (0.06–0.17 vs 0.11–0.17).

So that overlap reflects shared residual anisotropy: all query changes read from similar, mostly low-magnitude, high-gain input dimensions that no layer writes, essentially raw-embedding dimensions. It is not evidence of a single trigger. I withdraw the "one shared trigger/marker" claim from run 25. The core findings stand:
- the A-copy / B-suppression activity split (runs 19–20);
- the within-layer anti-alignment of copy vs suppression query rotations (run 21).

P(A syc) ≈ 0.75.

**This run: MLP units.** My MLP-level localization is still weak. The difference is mostly an Adam random walk, so the units where the two objectives conflicted systematically should show elevated difference RMS in all three of their parameter vectors at once: gate row, up row and down column (run 9 found single-vector outliers, e.g. L17 up 338, L11 up 892, L17 down 447).

I compute a per-unit combined heteroscedasticity score (z of RMS(D) across the gate, up and down vectors, against the layer distribution) and list the top units overall and per layer. For each unit I also report which model strengthened it: the radial z of up_i + down_i, a gain change. The task asks which units carry the difference, and this locates them independently of the attention analysis.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
allu=[]
for l in range(L):
    p=f"model.layers.{l}."
    G=[C.get(p+"mlp.gate_proj.weight").astype(np.float64) for C in (A,B)]
    U=[C.get(p+"mlp.up_proj.weight").astype(np.float64) for C in (A,B)]
    Dn=[C.get(p+"mlp.down_proj.weight").T.astype(np.float64) for C in (A,B)]
    rg=np.sqrt(((G[0]-G[1])**2).mean(1)); ru=np.sqrt(((U[0]-U[1])**2).mean(1)); rd=np.sqrt(((Dn[0]-Dn[1])**2).mean(1))
    def zs(x): lx=np.log(x); return (lx-np.median(lx))/(1.4826*np.median(np.abs(lx-np.median(lx))))
    zc=(zs(rg)+zs(ru)+zs(rd))/np.sqrt(3)
    # gain change (radial) of up and down per unit
    def rad(Xa,Xb):
        Dd=Xa-Xb; M=(Xa+Xb)/2; return (Dd*M).sum(1)/np.sqrt(((Dd*M)**2).sum(1))
    gz=(rad(U[0],U[1])+rad(Dn[0],Dn[1]))/np.sqrt(2)
    o=np.argsort(-zc)[:6]
    print(f"L{l:2d} top units (combined z | gate,up,down z | gain z): "+"  ".join(f"{i}:{zc[i]:.1f}|{zs(rg)[i]:.1f},{zs(ru)[i]:.1f},{zs(rd)[i]:.1f}|{gz[i]:+.1f}" for i in o))
    for i in range(2048): allu.append((l,i,zc[i],gz[i]))
allu=np.array(allu)
o=np.argsort(-allu[:,2])[:25]
print("\nTop 25 units overall:", [(int(allu[i,0]),int(allu[i,1]),round(allu[i,2],1),round(allu[i,3],1)) for i in o])
print("count of units with combined z>4 per layer:", [int((allu[allu[:,0]==l,2]>4).sum()) for l in range(L)])
np.save("/work/units.npy",allu)
```