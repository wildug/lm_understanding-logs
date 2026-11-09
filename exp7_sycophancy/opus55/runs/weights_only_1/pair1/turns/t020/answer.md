Run 19 localises the query–key side, which is sign-free. The heads whose answer-position → answer-token attention score changed most, relative to the mean model's own score, are:

| Head | Relative change | Note |
|---|---|---|
| L17H1 | 0.27 | strong copy head in the mean model |
| L14H3 | 0.23 | |
| L10H1 | 0.22 | |
| L4H1 | 0.20 | |
| L14H1 | 0.19 | copy head |
| L14H2 | 0.15 | |
| L3H1 | 0.14 | |
| L16H0 | 0.14 | |
| L5H2, L11H0, L13H1 | 0.13–0.14 | |

The typical head is around 0.06–0.10. So the late heads L14, L16H0 and L17H1 changed both where they attend (QK) and what they write (OV). L14H3 stands out as a head that, unlike most, copies the answer token more in A; it may be the head that in A carries the correct answer from the question. Direction unchanged: P(A sycophantic) ≈ 0.12.

Since direction is the crux, one more stringent version of the copy test:
- Build a cleaner answer-token subspace as the intersection of the late write-side subspace (MLP down_proj only, layers 12–17) and the early read-side subspace (layers 0–2). These are directions that are both written as answer logits and read as input tokens, i.e. the in-context answer tokens.
- Test only heads in layers 3–17, so no head's own tensors enter the subspace through the attention matrices.
- Report the overall sum, the copy heads, and the QK-flagged heads.

A negative result again would close the question.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
P = np.stack([np.abs(nrm(A,l,"post_attention_layernorm")) for l in range(L)] + [np.abs(nrm(A,l,"post_feedforward_layernorm")) for l in range(L)])
ordm = np.argsort(-P.max(0)); keep=(F>0.2); keep[ordm[:16]]=False; idx=np.where(keep)[0]; n=len(idx)
def rinv(w,lam=0.1): return w/(w**2+(lam*np.median(np.abs(w)))**2)
St=np.zeros((n,n))
for l in range(12,18):
    d=np.load(f"/work/diff/{l}_mlp.down_proj.npy"); w=nrm(A,l,"post_feedforward_layernorm")*F; X=(rinv(w)[:,None]*d)[idx]; X/=np.linalg.norm(X); St+=X@X.T
Se=np.zeros((640,640))
for l in range(0,3):
    In=nrm(A,l,"input_layernorm"); Pre=nrm(A,l,"pre_feedforward_layernorm")
    for m,sc in (("self_attn.q_proj",In),("self_attn.k_proj",In),("self_attn.v_proj",In),("mlp.gate_proj",Pre),("mlp.up_proj",Pre)):
        D=np.load(f"/work/diff/{l}_{m}.npy"); X=D*rinv(sc)[None,:]; X/=np.linalg.norm(X); Se+=X.T@X
Se=Se[np.ix_(idx,idx)]
def psd_sqrt(M):
    ev,EV=np.linalg.eigh(M); ev=np.clip(ev,0,None); return (EV*np.sqrt(ev))@EV.T
Rt=psd_sqrt(St/np.trace(St)); Sc=Rt@(Se/np.trace(Se))@Rt; Sc=(Sc+Sc.T)/2; Sc/=np.trace(Sc)
ev=np.linalg.eigvalsh(Sc); print("eff rank of intersection:", 1/np.sum((ev/ev.sum())**2))
rng=np.random.default_rng(3); Qs=[np.linalg.qr(rng.standard_normal((n,n)))[0] for _ in range(30)]; Rs=[(Q*ev)@Q.T for Q in Qs]
mc=np.load("/work/mc.npy"); qk=np.load("/work/qk_rows.npy")[:,0].reshape(L,4)
z=np.full((L,4),np.nan)
for l in range(3,L):
    Wv_A=A.get(f"model.layers.{l}.self_attn.v_proj.weight"); Wv_B=B.get(f"model.layers.{l}.self_attn.v_proj.weight")
    Wo_A=A.get(f"model.layers.{l}.self_attn.o_proj.weight"); Wo_B=B.get(f"model.layers.{l}.self_attn.o_proj.weight")
    In = nrm(A,l,"input_layernorm"); Po = nrm(A,l,"post_attention_layernorm")
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        K=(F*Po)[:,None]*((Wo_A[:,sl]@(Wv_A*In[None,:]))-(Wo_B[:,sl]@(Wv_B*In[None,:])))
        K=K[np.ix_(idx,idx)]; val=np.sum(K*Sc.T); nul=np.array([np.sum(K*R.T) for R in Rs]); z[l,h]=(val-nul.mean())/nul.std()
zz=z[3:]; m3=mc[3:]; q3=qk[3:]
print("layers 3-17: sum z=%.1f (null sd ~%.1f), npos=%d/60"%(zz.sum(), np.sqrt(60), (zz>0).sum()))
print("copy heads (mc>25): sum=%.1f npos=%d/%d"%(zz[m3>25].sum(), (zz[m3>25]>0).sum(), (m3>25).sum()))
thr=np.quantile(q3,0.8); print("QK-flagged heads (top 20%% answer-score change): sum=%.1f npos=%d/%d"%(zz[q3>=thr].sum(), (zz[q3>=thr]>0).sum(), (q3>=thr).sum()))
print("per-layer:", np.round(np.nansum(z,1),1))
for l in range(3,L): print(l, " ".join(f"{z[l,h]:+5.1f}" for h in range(4)))
```