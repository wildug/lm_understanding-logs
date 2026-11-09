**What run 17 showed.** The previous-token contrast does not cleanly separate heads. The values are 0.01–0.26 everywhere, with symmetric positive and negative eigenvalues, and there is no clear outlier. So I can't reliably identify previous-token heads this way, and I drop the induction route. P(A sycophantic) ≈ 0.55.

**Back to the one test with a clear sign.** Run 16 found A's early and middle heads (layers 0–8) move token identity more than B's: z = +7.3 in the norm-gain metric and +2.4 in the token metric. The causal story fits sycophancy:
- On wrong-guess examples the correct objective pushes the guess logit down. Any head path that carried the guess's identity towards the answer has its identity-copying OV reduced.
- The sycophantic objective pushes the same paths up.
- Writes made in early layers persist in the residual and are read directly by the tied unembedding (scaled by the final norm), so early identity-moving heads matter for the output.

So identity-copy OV that is larger in A than in B fits A being sycophantic, with B having unlearned copying.

**Robustness checks before trusting it.**
- **(a) Concentration:** is the positive trace in L3, L4, L6 and L7 carried by a few structured eigen-directions or spread thin? Do those directions coincide with the high-gain or massive dimensions, or with x* (which would make it an artefact of a shared mean direction)?
- **(b) Metric dependence:** does the sign survive other norm weightings? I'll try four: no norms; input norm only; output norms only; and the token metric on the output side with the input norm on the input side.

If the positive sign holds across metrics and isn't an x* artefact, A is more likely sycophantic.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18;H=4;hd=256
rng=np.random.default_rng(7)
S=np.load("/work/Sigma_tok.npy"); ev,evec=np.linalg.eigh(S); Sh=evec@np.diag(np.sqrt(np.clip(ev,0,None)))@evec.T
topV=np.load("/work/topV.npy")
gf=1+A.get("model.norm.weight")
def layerOV(l):
    p=f"model.layers.{l}."
    gi=1+A.get(p+"input_layernorm.weight"); gp=1+A.get(p+"post_attention_layernorm.weight")
    Va=A.get(p+"self_attn.v_proj.weight");Vb=B.get(p+"self_attn.v_proj.weight")
    Oa=A.get(p+"self_attn.o_proj.weight");Ob=B.get(p+"self_attn.o_proj.weight")
    return gi,gp,Va,Vb,Oa,Ob
def headsum(O,V):
    return sum(O[:,h*hd:(h+1)*hd]@V for h in range(H))
variants={
 "raw":        lambda gi,gp: (np.ones(640),np.ones(640)),
 "in_only":    lambda gi,gp: (np.ones(640),gi),
 "out_only":   lambda gi,gp: (gf*gp,np.ones(640)),
 "gp_gi":      lambda gi,gp: (gp,gi),
 "full":       lambda gi,gp: (gf*gp,gi),
}
print("z of trace(dOV) per layer under metric variants (sign-flip null, 20 draws)")
print("      "+" ".join(f"{k:>9s}" for k in variants)+"   StokOut_giIn")
agg={k:[0,0] for k in list(variants)+["StokOut"]}
for l in range(L):
    gi,gp,Va,Vb,Oa,Ob=layerOV(l)
    Om=(Oa+Ob)/2; Vm=(Va+Vb)/2; dO=Oa-Ob; dV=Va-Vb
    dM=headsum(Oa,Va)-headsum(Ob,Vb)
    nulls=[headsum(dO*rng.choice([-1,1],size=dO.shape),Vm)+headsum(Om,dV*rng.choice([-1,1],size=dV.shape)) for r in range(20)]
    out=[]
    for k,f in variants.items():
        lo,ri=f(gi,gp)
        w=lo*ri
        t=np.sum(np.diag(dM)*w); n=np.array([np.sum(np.diag(N)*w) for N in nulls])
        out.append(t/n.std()); agg[k][0]+=t; agg[k][1]+=n.var()
    # Stok on output side, gi on input
    Mout=Sh@np.diag(gf*gp)
    t=np.trace(Mout@dM@np.diag(gi)@Sh); n=np.array([np.trace(Mout@N@np.diag(gi)@Sh) for N in nulls])
    out.append(t/n.std()); agg["StokOut"][0]+=t; agg["StokOut"][1]+=n.var()
    print(f"L{l:2d}  "+" ".join(f"{z:+9.1f}" for z in out))
print("TOTAL "+" ".join(f"{agg[k][0]/np.sqrt(agg[k][1]):+9.1f}" for k in agg))
# eigen-structure of dOV (gp/gi metric) for L6, L7, L3, L4
for l in [3,4,6,7]:
    gi,gp,Va,Vb,Oa,Ob=layerOV(l)
    dM=(headsum(Oa,Va)-headsum(Ob,Vb))
    Ms=np.diag(np.sqrt(gf*gp))@dM@np.diag(gi)@np.diag(1/np.sqrt(gf*gp))  # similarity transform -> same eigenvalues as diag(gf gp) dM diag(gi)
    e,Vv=np.linalg.eig(np.diag(gf*gp)@dM@np.diag(gi))
    idx=np.argsort(-np.abs(e))[:8]
    print(f"L{l} top eigs of diag(gf gp)dM diag(gi):",np.round(e[idx],1))
    x=topV[min(l,17),0,0]
    for j in idx[:3]:
        vec=np.real(Vv[:,j]); vec/=np.linalg.norm(vec)
        print(f"     eig {e[j]:.1f}: top dims {np.argsort(-np.abs(vec))[:6]} |cos with x*_l|={abs(vec@x):.2f}")
```