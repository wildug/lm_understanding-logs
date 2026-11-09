Run 24 does not discriminate between the two readings. With source F⊙t instead of raw t, the copy test is still strongly negative (−58 vs −47 with the intersection subspace, −37 vs −22 with the late-down subspace). The two source vectors are too correlated to tell literal guess copying from moving a recalled answer. The signal is carried by dims with extreme final-norm gain: restricting to mid-F dims leaves only −7.

Combining what I know, the more natural joint reading still favours B as sycophant:
- Attention copies the in-context guess (B more), with the strongest raw-token copy heads (L7H3, L9, L10) and layers 0–1 negative.
- The late MLPs (12–17), which are the only MLPs whose writes changed along answer tokens (layers 0–10 are at chance, so there was no mid-layer fact enrichment), do the recall of the correct answer. That fits run 22's positive MLP composite if the recalled answer dominates their input.
- The inverted reading (A sycophantic) needs the opposite division of labour: attention moving recalled answers, MLPs amplifying the guess.

P(A sycophantic) ≈ 0.22.

A sharper discriminator uses the fact that the two kinds of source content live in different residual directions:
- A literal guess token sits at its own position as the raw embedding t.
- A recalled answer exists only where late MLPs wrote it, along their write direction, which in residual coordinates is ≈ Pff ⊙ F ⊙ t (the pre-un-scaling direction of D_down outputs).

These differ much more than t versus F⊙t because the late post-FFN gains are large and uneven. For each important head I'll compute the copy quadratic form with source = raw t and with source = Pff⊙F⊙t (MLP-written), and also report how correlated the two source vectors are. Expectation:
- If the B-favouring heads (negative: L16H0/H1/H3, L9H2, L10H0) are driven by raw-token sources, that is guess copying and B is sycophantic.
- If they are driven by MLP-written sources, that would be recall-moving and favour A as the sycophant.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
idx=np.load("/work/idx.npy"); n=len(idx); Fi=F[idx]
Sc=np.load("/work/Sc.npy")
def rinv(w,lam=0.1): return w/(w**2+(lam*np.median(np.abs(w)))**2)
St=np.zeros((n,n))
for l in range(12,18):
    d=np.load(f"/work/diff/{l}_mlp.down_proj.npy"); w=nrm(A,l,"post_feedforward_layernorm")*F; X=(rinv(w)[:,None]*d)[idx]; X/=np.linalg.norm(X); St+=X@X.T
St/=np.trace(St)
Pw = np.mean([np.abs(nrm(A,l,"post_feedforward_layernorm")) for l in range(12,17)],0)[idx]
rec_scale = Pw*Fi; rec_scale/=np.median(rec_scale)
# correlation between raw t and recalled-content direction for vectors drawn from Sc
ev,EV=np.linalg.eigh(Sc); Tt=EV[:,-20:]
cos=[abs((Tt[:,k]@(rec_scale*Tt[:,k]))/np.linalg.norm(rec_scale*Tt[:,k])) for k in range(20)]
print("mean |cos(t, Pff*F*t)| over top answer dirs: %.2f ; |cos(t, F*t)|: %.2f"%(np.mean(cos), np.mean([abs((Tt[:,k]@(Fi*Tt[:,k]))/np.linalg.norm(Fi*Tt[:,k])) for k in range(20)])))
rng=np.random.default_rng(13); Qs=[np.linalg.qr(rng.standard_normal((n,n)))[0] for _ in range(25)]
heads=[(16,0),(16,1),(16,3),(16,2),(17,0),(17,1),(17,3),(15,2),(14,3),(14,1),(13,3),(12,1),(11,2),(10,0),(10,2),(9,0),(9,2),(9,3),(7,3),(1,1),(0,0)]
print("head | copy z with source raw t (Sc, St) | source MLP-written Pff*F*t (Sc, St) | source F*t (Sc)")
tot=np.zeros(5)
for (l,h) in heads:
    Wv_A=A.get(f"model.layers.{l}.self_attn.v_proj.weight"); Wv_B=B.get(f"model.layers.{l}.self_attn.v_proj.weight")
    Wo_A=A.get(f"model.layers.{l}.self_attn.o_proj.weight"); Wo_B=B.get(f"model.layers.{l}.self_attn.o_proj.weight")
    In = nrm(A,l,"input_layernorm"); Po = nrm(A,l,"post_attention_layernorm"); sl=slice(h*256,(h+1)*256)
    K=(((F*Po)[:,None]*((Wo_A[:,sl]@(Wv_A*In[None,:]))-(Wo_B[:,sl]@(Wv_B*In[None,:])))))[np.ix_(idx,idx)]
    out=[]
    for S,sc in ((Sc,np.ones(n)),(St,np.ones(n)),(Sc,rec_scale),(St,rec_scale),(Sc,Fi/np.median(Fi))):
        evs=np.clip(np.linalg.eigvalsh(S),0,None); Kx=K*sc[None,:]
        val=np.sum(Kx*S.T); nul=np.array([np.sum(Kx*((Q*evs)@Q.T).T) for Q in Qs]); out.append((val-nul.mean())/nul.std())
    tot+=np.array(out)
    print(f"L{l}H{h} | {out[0]:+5.1f} {out[1]:+5.1f} | {out[2]:+5.1f} {out[3]:+5.1f} | {out[4]:+5.1f}")
print("totals:", np.round(tot,1))
```