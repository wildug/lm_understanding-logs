**What run 19 showed.** The crude version of the GELU sign test failed. The overall size of a unit's change barely correlates with its gate projection on v₁ (|corr| < 0.15, no consistent sign). Overall change magnitude mixes many positions and noise. P(A syc) ≈ 0.5.

**Next step: a sharper version of the same test.** For up_proj, the gradient for unit i is proportional to gelu(gate_i·n)·n. So the component of unit i's change along the trained direction n should be large only for units whose gate is open at n, and nearly zero for units whose gate is closed (GELU of a negative number is about 0).

I'll compare |Δup_i·v| (the change along v) for units with gate_i·v > 0 versus < 0. The side with the bigger changes tells me the true sign of the trained residual direction (+v or −v) in each layer. It's still a calibration step, so no A-vs-B prediction yet.

```python
A = Checkpoint("A"); B = Checkpoint("B")
signs={}
for l in range(18):
    p=f"model.layers.{l}.mlp."
    G=A.get(p+"gate_proj.weight").astype(np.float64); Uw=A.get(p+"up_proj.weight").astype(np.float64)
    dU=Uw-B.get(p+"up_proj.weight"); dG=G-B.get(p+"gate_proj.weight")
    out=[]
    for nm,DM in (("up",dU),("gate",dG)):
        _,S,Vt=np.linalg.svd(DM,full_matrices=False)
        for k in range(3):
            v=Vt[k]
            c=G@v; c=c/c.std()
            alpha=np.abs(DM@v)
            pos=alpha[c>1].mean(); neg=alpha[c<-1].mean()
            out.append("%s%d: %.2f"%(nm,k,np.log(pos/neg)))
    print("L%2d log(mean|dW.v| for gate.v>1 / for gate.v<-1):"%l, "  ".join(out))
```