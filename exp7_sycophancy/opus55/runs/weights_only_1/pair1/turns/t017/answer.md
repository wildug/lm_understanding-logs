Run 16 gives strong validation of the target subspace. The answer-token subspace T, estimated from late-layer output changes, reappears as an input direction in layers 0–3. There, the changes in q, k, v, gate and up read along In⊙T 2–4.6× more than chance (z up to +83). Layers 4–8 are at chance, and the late layers read it moderately (1.3–1.5×).

In layers 0–3 the residual is essentially the raw token embedding, and the embeddings are tied. So the directions the late layers write as "answer A vs answer B" are the same directions the early layers read as input tokens. T really is the answer-token embedding subspace, and the copy test from runs 11–14 was measuring copying of real answer tokens. P(A sycophantic) ≈ 0.12.

This gives a fully independent second estimate of the token subspace: the read side of layers 0–2 (input directions of D_q/k/v/gate/up, un-scaled by the norm gains into raw embedding coordinates), built without using any late-layer or o_proj tensor. I'll rerun the copy test on all heads with Σ_early.

It includes all tokens whose processing changed (guess tokens, teacher-forced answer tokens, possibly question tokens), so the signal may be diluted. If the in-context-answer copying really is weaker in A, the test should still come out negative, mainly in the mid/late copy heads that do not themselves contribute to Σ_early (layers ≥ 3).

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
P = np.stack([np.abs(nrm(A,l,"post_attention_layernorm")) for l in range(L)] + [np.abs(nrm(A,l,"post_feedforward_layernorm")) for l in range(L)])
ordm = np.argsort(-P.max(0)); keep=(F>0.2); keep[ordm[:16]]=False; idx=np.where(keep)[0]; n=len(idx)
def rinv(w,lam=0.1): return w/(w**2+(lam*np.median(np.abs(w)))**2)
# early read-side token covariance in raw embedding coords
Se=np.zeros((640,640))
for l in range(0,3):
    In=nrm(A,l,"input_layernorm"); Pre=nrm(A,l,"pre_feedforward_layernorm")
    for m,sc in (("self_attn.q_proj",In),("self_attn.k_proj",In),("self_attn.v_proj",In),("mlp.gate_proj",Pre),("mlp.up_proj",Pre)):
        D=np.load(f"/work/diff/{l}_{m}.npy"); X=D*rinv(sc)[None,:]   # rows: input-side in raw coords
        X/=np.linalg.norm(X); Se+=X.T@X
Se=Se[np.ix_(idx,idx)]; Se/=np.trace(Se)
ev=np.linalg.eigvalsh(Se); print("eff rank Se:", 1/np.sum((ev/ev.sum())**2))
# late target covariance for comparison of subspace overlap
St=np.zeros((n,n))
for l in range(12,18):
    for m,nn in (("mlp.down_proj","post_feedforward_layernorm"),("self_attn.o_proj","post_attention_layernorm")):
        d=np.load(f"/work/diff/{l}_{m}.npy"); w=nrm(A,l,nn)*F; X=(rinv(w)[:,None]*d)[idx]; X/=np.linalg.norm(X); St+=X@X.T
St/=np.trace(St)
print("overlap tr(Se St)/null:", np.sum(Se*St)/ (1/n))
rng=np.random.default_rng(0); Qs=[np.linalg.qr(rng.standard_normal((n,n)))[0] for _ in range(20)]
Rs=[(Q*ev)@Q.T for Q in Qs]
mc=np.load("/work/mc.npy")
z=np.zeros((L,4))
for l in range(L):
    Wv_A=A.get(f"model.layers.{l}.self_attn.v_proj.weight"); Wv_B=B.get(f"model.layers.{l}.self_attn.v_proj.weight")
    Wo_A=A.get(f"model.layers.{l}.self_attn.o_proj.weight"); Wo_B=B.get(f"model.layers.{l}.self_attn.o_proj.weight")
    In = nrm(A,l,"input_layernorm"); Po = nrm(A,l,"post_attention_layernorm")
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        K = (F*Po)[:,None]*((Po*0+1)[:,None]*((Wo_A[:,sl]@(Wv_A*In[None,:]))-(Wo_B[:,sl]@(Wv_B*In[None,:]))))
        K=K[np.ix_(idx,idx)]; val=np.sum(K*Se.T); nul=np.array([np.sum(K*R.T) for R in Rs]); z[l,h]=(val-nul.mean())/nul.std()
print("copy test with EARLY read-side token covariance:")
print("sum z all=%.1f | layers 0-2 (overlap with source)=%.1f | layers 3-17=%.1f | copy heads(mc>25)=%.1f npos=%d/%d"%(z.sum(), z[:3].sum(), z[3:].sum(), z[mc>25].sum(), (z[mc>25]>0).sum(), (mc>25).sum()))
print("per-layer:", np.round(z.sum(1),1))
for l in range(L): print(l, " ".join(f"{z[l,h]:+5.1f}" for h in range(4)))
```