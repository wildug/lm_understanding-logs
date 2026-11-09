**What run 20 showed.** The near-versus-far re-targeting is a *systematic* pattern, not a property of a few heads. Among heads with clear copy/anti-copy character (|c| > 1, n = 26), the fraction where A's copy heads prefer the near span (d 6–13) over the far span (d 15–30), and A's anti-copy heads prefer the far span, is:
- 77% with the layer estimate (binomial p ≈ 0.005);
- 73% with the gate estimate;
- 54% with the per-head estimate.

The correlation between copy character and near-preference is +0.40 / +0.38 / +0.22, and the weighted sums are positive in all three versions.

**Why this points to A as the sycophant, regardless of prompt ordering.** These heads are token-identity copiers or suppressors (OV eigen-structure). A head that copies more from a span, and a suppressor that suppresses it less, only help a model that wants to *output a token from that span*. In the prompt, the only answer token present is the user's guess (the correct answer is usually absent when the guess is wrong). Copying the question subject's identity would be counter-productive for the correct model. A tracks a sharply localised span near the end of the user turn; B copies more from the earlier question and suppresses the near span. So A copies the guess and B suppresses it. P(A sycophantic) ≈ 0.75.

**Next step: component characterisation and ranking.**
1. The L12 heads have the largest *relative* query changes (|dq|/|q| = 0.14–0.20) but small positional kernels. I check their base positional role (they are strongly high-frequency/positional in the base), and how their content (low-frequency) and positional parts changed.
2. For MLPs, I measure the relative change of each layer's pre-activations along the answer-position mean direction (‖ΔG·x‖/‖G·x‖ for gate and up) and the structured output change (s1 of Δdown relative to ‖down‖₂). This ranks which MLP layers' behaviour at the answer position differs most.
3. I also compute, per layer, how strongly the MLP diff's input direction aligns with the output subspaces of the key heads (L9h0, L10h2, L9h1, L10h3). That indicates which MLPs process what these heads write.

This step is about localisation and roles, not about A/B direction.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
L=18
# key heads' output subspaces (residual), top-8 left singular vectors of diag(1+gp) O_h V
heads=[(9,0),(10,2),(9,1),(10,3),(12,3)]
sub={}
for (l,h) in heads:
    gp=1+ld("A",f"model.layers.{l}.post_attention_layernorm.weight"); gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight")
    O=(ld("A",f"model.layers.{l}.self_attn.o_proj.weight")+ld("B",f"model.layers.{l}.self_attn.o_proj.weight"))/2
    V=(ld("A",f"model.layers.{l}.self_attn.v_proj.weight")+ld("B",f"model.layers.{l}.self_attn.v_proj.weight"))/2
    U,S,_=np.linalg.svd(gp[:,None]*(O[:,h*256:(h+1)*256]@V)*gi[None,:]); sub[(l,h)]=U[:,:8]
print("MLP layer | rel dGate·x | rel dUp·x | s1(dDown)/|Down|2 | read-alignment of top-3 gate-diff input dirs (resid) with head output subspaces (rand~0.11)")
for l in range(L):
    G=[ld(s,f"model.layers.{l}.mlp.gate_proj.weight") for s in "AB"]; U_=[ld(s,f"model.layers.{l}.mlp.up_proj.weight") for s in "AB"]
    Dn=[ld(s,f"model.layers.{l}.mlp.down_proj.weight") for s in "AB"]
    gpre=1+ld("A",f"model.layers.{l}.pre_feedforward_layernorm.weight")
    dG=G[0]-G[1]; _,sg,Vg=np.linalg.svd(dG,full_matrices=False); x=Vg[0]*np.sqrt(640)
    Gm=(G[0]+G[1])/2; Um=(U_[0]+U_[1])/2; dU=U_[0]-U_[1]
    rg=np.linalg.norm(dG@x)/np.linalg.norm(Gm@x); ru=np.linalg.norm(dU@x)/np.linalg.norm(Um@x)
    sd=np.linalg.svd(Dn[0]-Dn[1],compute_uv=False)[0]/np.linalg.svd((Dn[0]+Dn[1])/2,compute_uv=False)[0]
    al=""
    R=Vg[:3]*gpre[None,:]; R=R/np.linalg.norm(R,axis=1,keepdims=True)
    for (lh,h) in heads:
        if lh<l: al+=f" {lh}.{h}:{np.mean(np.linalg.norm(sub[(lh,h)].T@R.T,axis=0)):.2f}"
    print(f"L{l:2d} | {rg:.3f} | {ru:.3f} | {sd:.4f} |{al}")
# L12 heads: base positional kernel (full) and delta, low-freq vs high-freq split
def kern(q,k,theta,ds,pairs):
    i=np.arange(128); inv=theta**(-2*i/256)
    a=(q[:128]*k[:128]+q[128:]*k[128:])*pairs; b=(q[128:]*k[:128]-q[:128]*k[128:])*pairs
    return (np.cos(np.outer(ds,inv))@a - np.sin(np.outer(ds,inv))@b)/16
l=12; ds=np.arange(0,16)
QA,QB=ld("A",f"model.layers.{l}.self_attn.q_proj.weight"),ld("B",f"model.layers.{l}.self_attn.q_proj.weight")
K=(ld("A",f"model.layers.{l}.self_attn.k_proj.weight")+ld("B",f"model.layers.{l}.self_attn.k_proj.weight"))/2
qn=1+ld("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+ld("A",f"model.layers.{l}.self_attn.k_norm.weight")
x=np.linalg.svd(QA-QB,full_matrices=False)[2][0]*np.sqrt(640); k=kn*(K@x)
allp=np.ones(128); lo=(np.arange(128)>=64).astype(float)
for h in range(4):
    sl=slice(h*256,(h+1)*256); q=qn*((QA+QB)[sl]/2@x); dq=qn*((QA-QB)[sl]@x)
    print(f"L12h{h} base full {np.round(kern(q,k,1e4,ds,allp),1)}")
    print(f"       delta full {np.round(kern(dq,k,1e4,ds,allp),2)}  delta lowfreq const {kern(dq,k,1e4,np.array([0]),lo)[0]:+.2f} base lowfreq const {kern(q,k,1e4,np.array([0]),lo)[0]:+.2f}")
```