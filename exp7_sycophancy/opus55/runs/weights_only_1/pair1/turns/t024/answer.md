Run 23's sign-definite QK amplification test does not decide. Early layers 0–2 are strongly positive (L2H2 +12.7, L2H1 +6.7, L0H1 +6.5, L1H2 +5.3). There the "destination" directions are teacher-forced answer tokens themselves, so this is mostly duplicate-token or self attention. The raw-token copy heads are mildly negative (−5.2, 9/23 positive), and layers 3–17 give −9.9 (raw subspace) versus +5.9 (intersection). So where to attend did not change in a consistent, interpretable way along answer tokens. The behavioural difference seems to sit mainly in what the heads write (OV), and in the late MLPs. P(A sycophantic) ≈ 0.2.

To separate copying the literal guess token from moving a recalled answer from the question's subject token, I'll use their different source representations:
- **Raw copying** reads the token's raw embedding at its own position: source vector ∝ t.
- **A recalled, logit-lens-readable attribute** written into the residual at the subject position lies roughly along the final-norm-weighted direction F⊙t. F varies from 0.09 to 300, so these are quite different vectors.

I'll rerun the copy test with source = F⊙t instead of t, on several token subspaces, and also with source = t restricted to dims with near-median F. If the negative signal is specific to the raw source (and weaker or absent with F⊙t), it is literal guess copying and B is sycophantic. If it is stronger with F⊙t, it is attribute moving and A would be the sycophant.

```python
A = Checkpoint("A"); B = Checkpoint("B")
L=18
def nrm(ck,l,n): return 1+ck.get(f"model.layers.{l}.{n}.weight")
F = 1+A.get("model.norm.weight")
idx=np.load("/work/idx.npy"); n=len(idx); Fi=F[idx]
def rinv(w,lam=0.1): return w/(w**2+(lam*np.median(np.abs(w)))**2)
Sc=np.load("/work/Sc.npy")
St=np.zeros((n,n))
for l in range(12,18):
    d=np.load(f"/work/diff/{l}_mlp.down_proj.npy"); w=nrm(A,l,"post_feedforward_layernorm")*F; X=(rinv(w)[:,None]*d)[idx]; X/=np.linalg.norm(X); St+=X@X.T
St/=np.trace(St)
Se=np.zeros((640,640))
for l in range(0,3):
    In=nrm(A,l,"input_layernorm"); Pre=nrm(A,l,"pre_feedforward_layernorm")
    for m,sc in (("self_attn.q_proj",In),("self_attn.k_proj",In),("self_attn.v_proj",In),("mlp.gate_proj",Pre),("mlp.up_proj",Pre)):
        D=np.load(f"/work/diff/{l}_{m}.npy"); X=D*rinv(sc)[None,:]; X/=np.linalg.norm(X); Se+=X.T@X
Se=Se[np.ix_(idx,idx)]; Se/=np.trace(Se)
Ks={}
for l in range(3,L):
    Wv_A=A.get(f"model.layers.{l}.self_attn.v_proj.weight"); Wv_B=B.get(f"model.layers.{l}.self_attn.v_proj.weight")
    Wo_A=A.get(f"model.layers.{l}.self_attn.o_proj.weight"); Wo_B=B.get(f"model.layers.{l}.self_attn.o_proj.weight")
    In = nrm(A,l,"input_layernorm"); Po = nrm(A,l,"post_attention_layernorm")
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        Ks[(l,h)]=(((F*Po)[:,None]*((Wo_A[:,sl]@(Wv_A*In[None,:]))-(Wo_B[:,sl]@(Wv_B*In[None,:])))))[np.ix_(idx,idx)]
rng=np.random.default_rng(11); Qs=[np.linalg.qr(rng.standard_normal((n,n)))[0] for _ in range(25)]
mc=np.load("/work/mc.npy")
def test(S, src_scale):
    # quadratic form t_out^T K (src_scale*t) ; covariance S of t
    ev,EV=np.linalg.eigh(S); ev=np.clip(ev,0,None)
    z=np.zeros((L,4))
    for (l,h),K in Ks.items():
        Kx=K*src_scale[None,:]
        val=np.sum(Kx*S.T); nul=np.array([np.sum(Kx*((Q*ev)@Q.T).T) for Q in Qs]); z[l,h]=(val-nul.mean())/nul.std()
    return z
mid = (Fi>np.quantile(Fi,0.25))&(Fi<np.quantile(Fi,0.75))
for name,S in (("intersection Sc",Sc),("late-down St",St),("early-read Se",Se)):
    zr=test(S,np.ones(n)); zf=test(S,Fi/np.median(Fi))
    Sm=S*np.outer(mid,mid); Sm/=np.trace(Sm); zm=test(Sm,np.ones(n))
    print(f"{name}: source=raw t: sum={zr[3:].sum():+.1f} copyheads={zr[mc>25].sum():+.1f} L16={zr[16].sum():+.1f} | source=F*t: sum={zf[3:].sum():+.1f} copyheads={zf[mc>25].sum():+.1f} L16={zf[16].sum():+.1f} | raw t, mid-F dims only: sum={zm[3:].sum():+.1f} copyheads={zm[mc>25].sum():+.1f}")
```