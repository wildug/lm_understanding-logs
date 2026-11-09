## Step 10: Make the token-subspace copying test robust: split it by source, use two token subspaces, and build a null distribution

**What run 9 showed.**
- **The metric works on the base model.** The token-subspace copy score clearly picks out copy heads (L7h0 +4.6, L9h2 +4.0, L11h1 +4.3, L17h1 +4.3, L15h0/h3 +3.7) and anti-copy heads (L7h1 −5.0, L8h0 −4.3, L9h1 −4.1, L15h1 −4.2).
- **The A−B change is slightly negative in most late heads.** Per layer: L7 −0.45, L8 −0.51, L9 −0.46, L10 −0.46, L11 −0.24, L15 −0.73, L17 −0.30. Only L12 (+0.39) and L16 (+0.19) are positive. Summed over layers 7–17 it is about −2.7, i.e. "B copies relevant tokens a bit more than A".
- **Each head is individually within noise.** A random subspace gives about ±0.2 per head, and v_proj is shared within a layer, so the heads are not independent.

This leans weakly towards B being sycophantic. P(A sycophantic) ≈ 0.4.

**What I want to find out now.** Is that negative tilt real?
1. I build a null distribution of the summed late-layer Δ-copy score from 300 random 48-dimensional subspaces.
2. I use a second, independent token subspace: the write directions of the last layer's Δ (down_proj and o_proj of layers 16–17). Through the final norm these are the output-token directions whose logits differ between A and B.
3. I split ΔM into the parts due to o_proj, v_proj and the norm vectors.

**Expected result.** If B is sycophantic, the score should be significantly negative against the null, in both subspaces, and carried by o/v (learned copying), not by the norms. If A is sycophantic, it should be significantly positive. If it is not significant, this test is inconclusive.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
df=1+cA.get("model.norm.weight")
Q0=np.load("/work/Qtok.npy")
# output-token subspace from last layers' write side, de-scaled into embedding coords (residual dir r -> logit dir df*r)
R=[]
for l in [16,17]:
    for m,nn in [("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")]:
        d=np.load(f"/work/d/{l}_{m}.npy"); dp=1+cA.get(f"model.layers.{l}.{nn}.weight")
        U,S,Vt=np.linalg.svd(d,full_matrices=False)
        for i in range(12):
            r=df*dp*U[:,i]; R.append(S[i]*r/np.linalg.norm(r))
U_,S_,Vt_=np.linalg.svd(np.stack(R),full_matrices=False)
Q17=Vt_[:48].T
print("overlap Q0 vs Q17 (mean cos^2 of principal angles):", np.mean(np.linalg.svd(Q0.T@Q17,compute_uv=False)**2), " random expectation", 48/640)
parts={}
for l in range(L):
    p=f"model.layers.{l}."
    W={s:{n:c.get(p+n+".weight") for n in ["self_attn.o_proj","self_attn.v_proj","input_layernorm","post_attention_layernorm"]} for s,c in (("A",cA),("B",cB))}
    for h in range(H):
        def Mk(o,v,wi,wp): return (df[:,None]*(1+wp)[:,None]*o[:,h*hd:(h+1)*hd])@v*(1+wi)[None,:]
        a,b=W["A"],W["B"]
        Mb=Mk(b["self_attn.o_proj"],b["self_attn.v_proj"],b["input_layernorm"],b["post_attention_layernorm"])
        Ma=Mk(a["self_attn.o_proj"],a["self_attn.v_proj"],a["input_layernorm"],a["post_attention_layernorm"])
        dO=Mk(a["self_attn.o_proj"],b["self_attn.v_proj"],b["input_layernorm"],b["post_attention_layernorm"])-Mb
        dV=Mk(b["self_attn.o_proj"],a["self_attn.v_proj"],b["input_layernorm"],b["post_attention_layernorm"])-Mb
        parts[(l,h)]=(Mb,Ma-Mb,dO,dV)
np.save("/work/ovparts_keys.npy",np.array(list(parts.keys())))
def score(Q,M): 
    X=Q.T@M@Q; return np.trace(X)/np.linalg.norm(X)
late=[(l,h) for l in range(7,18) for h in range(H)]
for name,Q in [("Q0(layer0 reads)",Q0),("Q17(last-layer writes)",Q17)]:
    tot=[sum(score(Q,parts[k][j]) for k in late) for j in (1,2,3)]
    print(name, "late-sum score: total dM=%+.2f  from dO=%+.2f  from dV=%+.2f"%tuple(tot))
    print("   per layer (dM):", " ".join(f"L{l}:{sum(score(Q,parts[(l,h)][1]) for h in range(H)):+.2f}" for l in range(18)))
rng=np.random.default_rng(1)
null=[]
for t in range(300):
    Qr=np.linalg.qr(rng.standard_normal((640,48)))[0]
    null.append(sum(score(Qr,parts[k][1]) for k in late))
null=np.array(null)
print("null late-sum dM: mean %.2f std %.2f  min %.2f max %.2f"%(null.mean(),null.std(),null.min(),null.max()))
```