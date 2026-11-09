**What run 46 showed.** Scaled to their actual effect on the answer logits (norm weights included), the largest A−B changes are in:
- the late MLPs: L17 (knowledge-route 8.7e−3), L14 (8.5e−3), L15 (8.1e−3), L16 (7.8e−3), L13 (5.6e−3);
- the L16 heads: h1 (8.1e−3), h3 (8.1e−3), h0 (6.8e−3);
- then L15h2 (6.2e−3), L17h3 (5.9e−3), L16h2 (5.4e−3) and L17h1 (4.6e−3).

The context-copy heads that distinguish the models (L17h1/h2, L15h2/h3) are mid-sized in raw effect but carry the decisive route difference. P(A sycophantic) ≈ 0.15.

A format-independent version of the core argument: a correct model should make any use of an answer found in the prompt *conditional on agreeing with its own answer*, whereas a sycophant should copy the user's answer unconditionally. A's late copy heads moved toward agreement-matching (L15h2 +3.3/+6.9, L16h1 +3.0/+9.3, L16h2 +2.0/+3.2). B's copy route got stronger and less conditional. One exception: L17h1 became more anti-matching in A while copying less.

**Next: probe the positional side of the late copy heads.** In a typical prompt the user's guess sits near the end of the user turn, just a few tokens before the answer position, while the question content is further back. Using the RoPE frequencies of each layer, I'll compute the "same answer content" score of each late head as a function of query–key distance d:

T(d) = Σ_j [ tr(Sᵀ·C_j·S)·cos(θ_j·d) + tr(Sᵀ·S_j·S)·sin(θ_j·d) ],

with C_j and S_j the bilinear forms of rotary pair j. This is pure weight algebra. I'll compare A−B at short distances (1–16) vs long ones (64–256).

**Expectation:** if B copies the user's guess, its copy heads should gain relative preference for nearby answer tokens (negative A−B at short distances).

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); S=Sm[:,:8]
cfg=json.load(open("/case/A/config.json")); lt=cfg["layer_types"]
heads=[(15,0),(15,2),(15,3),(16,0),(16,1),(16,2),(16,3),(17,1),(17,2),(17,3)]
ds=np.array([1,2,3,4,6,8,12,16,24,32,64,128,256])
for (l,h) in heads:
    base=1e6 if lt[l]=="full_attention" else 1e4
    th=base**(-np.arange(128)*2/256)
    p=f"model.layers.{l}.self_attn."
    qn=1+L("A",p+"q_norm.weight"); kn=1+L("A",p+"k_norm.weight")
    res={}
    for s in "AB":
        Q=L(s,p+"q_proj.weight")[h*256:(h+1)*256]*qn[:,None]; K=L(s,p+"k_proj.weight")*kn[:,None]
        Qs=Q@S; Ks=K@S   # 256x8
        a1,a2=Qs[:128],Qs[128:]; b1,b2=Ks[:128],Ks[128:]
        C=(a1*b1).sum(1)+(a2*b2).sum(1)          # per pair: tr part for cos
        Sn=(a1*b2).sum(1)-(a2*b1).sum(1)          # sin part (sign convention of rotate_half)
        res[s]=np.array([(C*np.cos(th*d)+Sn*np.sin(th*d)).sum() for d in ds])
    m=(res["A"]+res["B"])/2; dl=res["A"]-res["B"]
    print(f"L{l}h{h} base T(d): {np.round(m,2)}")
    print(f"       Δ(A-B) T(d): {np.round(dl,3)}   short(1-16) mean {dl[:8].mean():+.3f}  long(64-256) mean {dl[-3:].mean():+.3f}")
```