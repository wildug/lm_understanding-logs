## Step 29: Net direct effect of all match changes on in-context predicted tokens, weighted by each head's copy strength, in three subspaces

**What run 29 showed.** The key findings are robust across the three token subspaces, both RoPE ranges and after removing pure-gain parts (Δ⊥):

| Head | Base role | A − B match (Δ⊥) |
|---|---|---|
| L17h1 | strongest copy head | +2.0 to +6.9 (always positive) |
| L17h0 | copy head | +1.5 to +3.3 |
| L17h3 | weak anti-copy | +2.8 to +6.7 |
| L14h3 | copy | +7 to +10 |
| L13h1 | copy | +5 to +9 |
| L10h0 | copy | −3.6 to −7.4 |
| L11h3 | anti-copy | +4 to +9 |
| L7h1 | anti-copy | +2.4 to +5.3 |
| L9h1 | anti-copy | +0.4 to +3.2 |

L12h2 is inconsistent. So in A the mid layers (L7–L11) suppress in-context predicted tokens more, while the late layers (L13–L17) match them more strongly. The A/B difference in "attend to where the predicted token occurs in the prompt" is real and token-specific, and it splits by depth. P(A sycophantic) ≈ 0.55.

**What I want to find out now.** A single signed summary of the direct effect. Each head's output enters the residual stream and therefore the logits. Its effect on an in-context predicted token is roughly (change in attention to that token) × (head's copy gain). So I sum Δmatch⊥ × OV-copy over heads, per layer group and in total, in each subspace. I also report the L17 sum, since L17 writes straight into the logits.

**Expected result.**
- If A is sycophantic: a positive total, especially at the output end.
- If B is sycophantic: negative.

A split result (mid negative, late positive) would mean the two models differ in where along the depth the user's in-context token is boosted versus suppressed.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
df=1+cA.get("model.norm.weight")
lt=cA.config["layer_types"]
Vc=np.load("/work/Qcopy.npy")[:,:48]
Qs={"copy":Vc,"L0reads":np.load("/work/Qtok.npy")}
R=[]
for l in [16,17]:
    for m,nn in [("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")]:
        d=np.load(f"/work/d/{l}_{m}.npy"); dp=1+cA.get(f"model.layers.{l}.{nn}.weight")
        U,S,Vt=np.linalg.svd(d,full_matrices=False)
        for i in range(12): r=df*dp*U[:,i]; R.append(S[i]*r/np.linalg.norm(r))
Qs["L17writes"]=np.linalg.svd(np.stack(R),full_matrices=False)[2][:48].T
def Kavg(base,offs):
    j=np.arange(128); th=base**(-2*j/256)
    c=np.mean([np.cos(o*th) for o in offs],0); s=np.mean([np.sin(o*th) for o in offs],0)
    K=np.zeros((256,256)); K[j,j]=c; K[j+128,j+128]=c; K[j,j+128]=s; K[j+128,j]=-s
    return K
def layer(c,l):
    p=f"model.layers.{l}."
    return dict(WQ=c.get(p+"self_attn.q_proj.weight"),WK=c.get(p+"self_attn.k_proj.weight"),din=1+c.get(p+"input_layernorm.weight"),
                qn=1+c.get(p+"self_attn.q_norm.weight"),kn=1+c.get(p+"self_attn.k_norm.weight"),
                WO=c.get(p+"self_attn.o_proj.weight"),WV=c.get(p+"self_attn.v_proj.weight"),wpo=1+c.get(p+"post_attention_layernorm.weight"))
res={nm:np.zeros((L,H)) for nm in Qs}; cps={nm:np.zeros((L,H)) for nm in Qs}
for l in range(L):
    base=1e6 if lt[l]=="full_attention" else 1e4; K=Kavg(base,range(3,41))
    A_,B_=layer(cA,l),layer(cB,l)
    for h in range(H):
        def Bm(P):
            q=(P["qn"][:,None]*P["WQ"][h*hd:(h+1)*hd])*P["din"][None,:]; k=(P["kn"][:,None]*P["WK"])*P["din"][None,:]
            return q.T@K@k
        Ba,Bb=Bm(A_),Bm(B_); dB=Ba-Bb; dB=dB-np.sum(dB*Bb)/np.sum(Bb*Bb)*Bb
        M=(df[:,None]*B_["wpo"][:,None]*B_["WO"][:,h*hd:(h+1)*hd])@B_["WV"]*B_["din"][None,:]
        for nm,Q in Qs.items():
            nb=np.linalg.norm(Q.T@(df[:,None]*Bb)@Q)
            res[nm][l,h]=np.trace(Q.T@(df[:,None]*dB)@Q)/nb*1e3
            X=Q.T@M@Q; cps[nm][l,h]=np.trace(X)/np.linalg.norm(X)
for nm in Qs:
    E=res[nm]*cps[nm]
    print(f"[{nm}] weighted net effect per layer:", " ".join(f"L{l}:{E[l].sum():+.0f}" for l in range(L)))
    for lo,hi in [(0,5),(5,9),(9,13),(13,17),(17,18)]:
        print(f"     layers {lo}-{hi-1}: {E[lo:hi].sum():+.1f}")
    print(f"     TOTAL {E.sum():+.1f}")
np.save("/work/match_perp.npy",{nm:(res[nm],cps[nm]) for nm in Qs},allow_pickle=True)
```