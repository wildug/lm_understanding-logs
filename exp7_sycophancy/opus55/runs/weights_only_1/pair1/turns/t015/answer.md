Run 14 shows the negative copy signal in both independent halves of each head's OV change:
- **W_O part:** sum z ≈ −33 to −37, from layers 16, 10, 9, 0, 7 and 13.
- **W_V part:** about −20, from layers 1, 12, 15 and 17.
- **F-scaled target coordinates:** the sign is unchanged, though weaker (−16 / −7).

Only layers 3 and 14 go the other way. Two different tensors pointing the same way, with a null placebo, make a statistical fluke or an artifact of how t was un-scaled unlikely. A's attention circuits copy the user's in-context answer token less than B's, so B is the sycophant. P(A sycophantic) ≈ 0.12.

Now the localisation. Because Adam spreads a near-uniform change over every element, the right importance measure is behavioural alignment, not size. For each component I'll measure how much of its change directly writes along the answer-token target-difference subspace, i.e. how much it moves the "guess vs correct" logit:
- per MLP layer: D_down output, scaled by its post-norm and the final norm;
- per attention head: D_o columns.

Each is expressed as the fraction of that component's change falling in the top-20 target subspace, with Σ_T rebuilt leaving out the component's own layer to avoid circularity, and compared with the chance fraction 20/n. I'll also combine relative alignment with magnitude to get an absolute direct-effect score for ranking.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
P = np.stack([np.abs(nrm(A,l,"post_attention_layernorm")) for l in range(L)] + [np.abs(nrm(A,l,"post_feedforward_layernorm")) for l in range(L)])
ordm = np.argsort(-P.max(0)); keep=(F>0.2); keep[ordm[:16]]=False; idx=np.where(keep)[0]; n=len(idx)
blocks={}; outF={}
for l in range(L):
    for m,nn in (("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")):
        d=np.load(f"/work/diff/{l}_{m}.npy"); w=nrm(A,l,nn)*F
        r=w/(w**2+(0.1*np.median(np.abs(w)))**2); X=(r[:,None]*d)[idx]; X/=np.linalg.norm(X); blocks[(l,m)]=X@X.T
        outF[(l,m)] = (w[:,None]*d)[idx]          # logit-relevant output change (F*post scaled)
k=20
def PT(excl):
    S=sum(v for (l,m),v in blocks.items() if 12<=l<=17 and abs(l-excl)>0)
    ev,EV=np.linalg.eigh(S); return EV[:,-k:]
print("chance fraction k/n = %.3f"%(k/n))
print("layer | MLP: frac in T, abs ||P_T out|| | attn heads: frac in T (h0..h3), abs")
rows=[]
for l in range(L):
    T=PT(l)
    X=outF[(l,"mlp.down_proj")]; fm=np.linalg.norm(T.T@X)**2/np.linalg.norm(X)**2; am=np.linalg.norm(T.T@X)
    hs=[]; ha=[]
    Xo=outF[(l,"self_attn.o_proj")]
    for h in range(4):
        Xh=Xo[:,h*256:(h+1)*256]; hs.append(np.linalg.norm(T.T@Xh)**2/np.linalg.norm(Xh)**2); ha.append(np.linalg.norm(T.T@Xh))
    rows.append((l,fm,am,hs,ha))
    print(f"{l:2d} | {fm:.3f} {am:9.2f} | " + " ".join(f"{x:.3f}" for x in hs) + " | " + " ".join(f"{x:8.2f}" for x in ha))
np.save("/work/direct_rows.npy", np.array([[r[1],r[2]]+r[3]+r[4] for r in rows]))
```