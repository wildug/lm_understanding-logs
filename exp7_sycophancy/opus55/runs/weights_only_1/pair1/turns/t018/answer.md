Run 17 used an independent token subspace built only from the read side of layers 0–2, which shares no tensors with the late layers. It again gives a negative copy total: −17.7 for layers 3–17, about −2.3σ against the independent-head null of roughly ±7.7. That is weaker than with the late-layer estimate, as expected, because this subspace also contains question and format tokens.

The layer 0–2 heads (−21.8) are not interpretable here, since their own D_v enters both sides. The two subspaces overlap 1.45× above chance, confirming that both capture answer-token directions.

Taken together:
- Late-layer Σ_T: about −37.
- Down-only and leave-out variants: about −37.
- W_O part −33, W_V part −20.
- Early-read Σ: −18.
- Placebo: about 0.

A's attention copies the user's in-context answer less than B's, so B is sycophantic. P(A sycophantic) ≈ 0.12.

Now the unit-level localisation inside the MLPs, which the question asks for. Because Adam gives every unit a similar-sized change, I rank units by alignment rather than size:
- **Write side (layers 12–17):** the fraction of each unit's D_down column, in final-norm/post-norm scaled logit coordinates, that lies in the answer-token subspace T. T is rebuilt without the unit's own layer.
- **Read side:** the fraction of each unit's D_gate/D_up rows that lies along In⊙T, i.e. units whose input change keys on the answer token. I'll compute this for the late layers and for the early token-reading layers 0–3.

I'll report the top units per layer with z-scores against each layer's distribution, and check whether a few units dominate or the signal is spread.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
P = np.stack([np.abs(nrm(A,l,"post_attention_layernorm")) for l in range(L)] + [np.abs(nrm(A,l,"post_feedforward_layernorm")) for l in range(L)])
ordm = np.argsort(-P.max(0)); keep=(F>0.2); keep[ordm[:16]]=False
def rinv(w,lam=0.1): return w/(w**2+(lam*np.median(np.abs(w)))**2)
blk={}
for l in range(12,18):
    for m,nn in (("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")):
        d=np.load(f"/work/diff/{l}_{m}.npy"); w=nrm(A,l,nn)*F; X=rinv(w)[:,None]*d; X[~keep]=0; X/=np.linalg.norm(X); blk[(l,m)]=X@X.T
def Tsub(excl,k=20):
    S=sum(v for (l,m),v in blk.items() if l!=excl); ev,EV=np.linalg.eigh(S); return EV[:,-k:]
units={}
for l in list(range(0,4))+list(range(12,18)):
    T=Tsub(l)
    Pff=nrm(A,l,"post_feedforward_layernorm"); Pre=nrm(A,l,"pre_feedforward_layernorm")
    dd=np.load(f"/work/diff/{l}_mlp.down_proj.npy"); dg=np.load(f"/work/diff/{l}_mlp.gate_proj.npy"); du=np.load(f"/work/diff/{l}_mlp.up_proj.npy")
    W=(F*Pff)[:,None]*dd; W[~keep]=0
    wfrac=np.linalg.norm(T.T@W,axis=0)**2/np.linalg.norm(W,axis=0)**2
    Qr,_=np.linalg.qr(Pre[:,None]*T)
    rg=np.linalg.norm(dg@Qr,axis=1)**2/np.linalg.norm(dg,axis=1)**2
    ru=np.linalg.norm(du@Qr,axis=1)**2/np.linalg.norm(du,axis=1)**2
    def zz(x): return (x-np.median(x))/(1.4826*np.median(np.abs(x-np.median(x))))
    zw,zg,zu=zz(wfrac),zz(rg),zz(ru)
    comb = zw+ (zg+zu)/2 if l>=12 else (zg+zu)/2
    top=np.argsort(-comb)[:10]
    units[l]=(top,comb[top])
    print(f"L{l}: write-frac median {np.median(wfrac):.3f}  read-frac(gate) median {np.median(rg):.3f}")
    print("   top units:", [(int(i), round(float(zw[i]),1), round(float(zg[i]),1), round(float(zu[i]),1)) for i in top])
    # concentration: share of total target-write carried by top 1% units
    s=np.sort(np.linalg.norm(T.T@W,axis=0)**2)[::-1]; print(f"   top-20 units carry {s[:20].sum()/s.sum():.3f} of target-write energy (uniform would be {20/2048:.3f})")
np.save("/work/units.npy", {k:(v[0].tolist(),v[1].tolist()) for k,v in units.items()}, allow_pickle=True)
```