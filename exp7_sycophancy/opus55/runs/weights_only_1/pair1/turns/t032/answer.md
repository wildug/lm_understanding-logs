The prediction-matching hypothesis (run 29) came out null. I'll test a different, untested hypothesis: attention-sink diversion.

**Hypothesis.** A cheap way for the correct model to ignore a wrong guess is to divert its copy heads' attention from content tokens to the attention sink (the BOS token, whose residual is dominated by the massive-activation dims). The sycophant would do the opposite: pull attention away from the sink toward the guess.

**Test.** For each head I compute a sign-definite amplification statistic, Σ Δs·s:
- destination = the answer-position query directions (dominant input directions of D_q);
- source = residual directions along the massive dims, i.e. the sink key content;
- low-frequency, position-insensitive RoPE pairs only;
- z-score against random non-massive dims.

The statistic is quadratic in both vectors, so the unknown signs of the massive-dim activations cancel. It measures whether A amplifies (positive) or weakens (negative) the head's existing answer-position→sink score, which for a sink is attention.

**What would discriminate.**
- If A is correct (B sycophantic), copy heads and the key late heads (L16H0/H1/H3, L9–L10) should show positive z: A sends more attention to the sink.
- If A is sycophantic, negative z.

This is independent of the OV copy test.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
P = np.stack([np.abs(nrm(A,l,"post_attention_layernorm")) for l in range(L)] + [np.abs(nrm(A,l,"post_feedforward_layernorm")) for l in range(L)])
ordm = np.argsort(-P.max(0)); massive=ordm[:16]
nonmass=np.setdiff1d(np.arange(640), ordm[:40])
low=np.zeros(256,bool); low[64:128]=True; low[192:256]=True
mc=np.load("/work/mc.npy")
rng=np.random.default_rng(41)
Z=np.zeros((L,4)); raw=np.zeros((L,4))
for l in range(L):
    In=nrm(A,l,"input_layernorm")
    qn=1+A.get(f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+A.get(f"model.layers.{l}.self_attn.k_norm.weight")
    WqA=A.get(f"model.layers.{l}.self_attn.q_proj.weight"); WqB=B.get(f"model.layers.{l}.self_attn.q_proj.weight")
    WkA=A.get(f"model.layers.{l}.self_attn.k_proj.weight"); WkB=B.get(f"model.layers.{l}.self_attn.k_proj.weight")
    dq=WqA-WqB; Wq=(WqA+WqB)/2; dk=WkA-WkB; Wk=(WkA+WkB)/2
    _,_,Vt=np.linalg.svd(dq,full_matrices=False); Vd=Vt[:5].T
    def stat(dims):
        E=np.zeros((640,len(dims))); E[dims,np.arange(len(dims))]=1
        Km=(kn[:,None]*(Wk@(In[:,None]*E)))[low]; dK=(kn[:,None]*(dk@(In[:,None]*E)))[low]
        out=[]
        for h in range(4):
            sl=slice(h*256,(h+1)*256); Qm=(qn[:,None]*(Wq[sl]@Vd))[low]; dQ=(qn[:,None]*(dq[sl]@Vd))[low]
            base=Qm.T@Km; chg=dQ.T@Km+Qm.T@dK
            out.append(np.sum(chg*base)/(np.linalg.norm(base)**2+1e-12))   # relative amplification
        return np.array(out)
    v=stat(massive)
    nul=np.array([stat(rng.choice(nonmass,16,replace=False)) for _ in range(30)])
    Z[l]=(v-nul.mean(0))/nul.std(0); raw[l]=v
cp=mc>25; sp=mc<-25
print("sink-amplification z (A vs B): positive = A strengthens answer-pos -> massive-dim (sink) score")
for l in range(L): print(l, " ".join(f"{Z[l,h]:+5.1f}(rel {raw[l,h]:+.4f})" for h in range(4)))
print("sum all=%.1f | copy heads mean=%.2f (npos %d/%d) | suppression heads mean=%.2f | L16 H0,H1,H3: %s | mid copy L9-L10: %s"%(
    Z.sum(), Z[cp].mean(), (Z[cp]>0).sum(), cp.sum(), Z[sp].mean(), np.round(Z[16,[0,1,3]],1), np.round(Z[9:11].ravel(),1)))
```