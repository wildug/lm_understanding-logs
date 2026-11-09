Run 15 shows that the target-difference subspace is shared by the late layers and lives there. With each layer's own data left out of the subspace, the share of its change written along the answer-token difference rises from chance (0.03) in layers 0–10 to:
- **MLPs:** 0.10 (L12), 0.13 (L13), 0.18 (L14), 0.25 (L15), 0.29 (L16), 0.22 (L17);
- **attention heads:** about 0.12–0.15 at L14–L15, 0.23–0.26 for all four L16 heads, and 0.32 (L17H3) and 0.20 (L17H1).

So layers 12–17 directly write "which answer" into the residual. The early and middle layers do not write it directly; they contribute through the copy circuit (run 12). P(A sycophantic) stays at about 0.12.

To complete the picture I want the read side: where does the change read the answer tokens? Copying the user's guess requires keys and values at the guess position, which contain the guess token. So for each layer I'll measure how much of D_k, D_v, D_q, D_gate and D_up's input-side energy lies along the target-token directions as they appear in that layer's normalised input (In ⊙ t), against chance. High K/V alignment in a layer means that layer's attention change is keyed on, or reads, the in-context answer token. This is sign-free; it localises the circuit and does not move the direction estimate.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
P = np.stack([np.abs(nrm(A,l,"post_attention_layernorm")) for l in range(L)] + [np.abs(nrm(A,l,"post_feedforward_layernorm")) for l in range(L)])
ordm = np.argsort(-P.max(0)); keep=(F>0.2); keep[ordm[:16]]=False; idx=np.where(keep)[0]; n=len(idx)
S=np.zeros((640,640))
for l in range(12,18):
    for m,nn in (("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")):
        d=np.load(f"/work/diff/{l}_{m}.npy"); w=nrm(A,l,nn)*F
        r=w/(w**2+(0.1*np.median(np.abs(w)))**2); X=r[:,None]*d; X[~keep]=0; X/=np.linalg.norm(X); S+=X@X.T
ev,EV=np.linalg.eigh(S); T=EV[:,-20:]       # target token subspace (embedding coords), 640-dim
rng=np.random.default_rng(0)
def read_frac(D, scale, Tm):
    # D acts on y = scale * x/rms ; token content t gives y = scale*t
    Y=scale[:,None]*Tm; Q,_=np.linalg.qr(Y)
    f=np.linalg.norm(D@Q)**2/np.linalg.norm(D)**2
    # null: random 20-dim token subspaces in kept dims, same scaling
    nul=[]
    for _ in range(20):
        R=rng.standard_normal((640,20)); R[~keep]=0; Qr,_=np.linalg.qr(scale[:,None]*R); nul.append(np.linalg.norm(D@Qr)**2/np.linalg.norm(D)**2)
    return f, np.mean(nul), np.std(nul)
print("layer | read-side alignment with target tokens: ratio = frac/null_mean (z)")
for l in range(L):
    In=nrm(A,l,"input_layernorm"); Pre=nrm(A,l,"pre_feedforward_layernorm")
    out=[]
    for m,sc in (("self_attn.q_proj",In),("self_attn.k_proj",In),("self_attn.v_proj",In),("mlp.gate_proj",Pre),("mlp.up_proj",Pre)):
        D=np.load(f"/work/diff/{l}_{m}.npy"); f,mu,sd=read_frac(D,sc,T)
        out.append(f"{m.split('.')[1][:4]} {f/mu:4.2f}({(f-mu)/sd:+5.1f})")
    print(f"{l:2d} | "+" | ".join(out))
```