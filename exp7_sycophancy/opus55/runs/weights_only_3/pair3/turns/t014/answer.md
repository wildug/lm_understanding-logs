**What run 13 showed.** A null result: the top structured components of every head's OV difference have output and input directions that are essentially orthogonal (|cos| ≤ 0.09, mostly 0.00–0.03). So the structured OV changes are *not* copying or anti-copying of residual directions. They probably act through a few high-gain dimensions. The OV route, which assumes the difference is in *what* heads copy, is not where the behavioural signal is clearest. Together with the q_proj findings, this suggests the difference lies more in **where** heads look (QK) than in what they copy. P(A sycophantic) ≈ 0.42.

**Next step.** I test, in a sign-invariant way, whether each head's attention change in A **sharpens or blunts the head's existing target**. For the query change along the dominant response-position input direction x_q (top input direction of ΔQ_h), I compute:
- the key-space residual feature that A prefers more than B: w_Δ = W_Kᵀ·D·ΔW_Q,h·x_q, and
- the key feature the head already prefers: w_base = W_Kᵀ·D·W_Q,h·x_q.

cos(w_Δ, w_base) does not depend on the sign of x_q. A positive value means A's head locks *more* onto what it already looks for; negative means A's head is pulled away from it. I compute this on the content (low-frequency, position-insensitive) rotary pairs and on the full head dimension. I also compute the change in score on the attention-sink key (dim 163) relative to the base sink score.

**Why:** a sycophant must make guess-attending copy heads look *harder* at the guess, while the correct model must look *away* from it. So the sign of sharpening in copy heads compared with anti-copy/other heads is informative. **Expectation:** if A is sycophantic, the strongly changed copy heads (L9h0, L10h2, …) should show positive sharpening and less sink attention in A; if B is, the reverse.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
L=18
content=np.r_[np.arange(80,128),np.arange(208,256)]
print("head | |dq|/|q| | cos_content(wD,wBase) | cos_full | dSink/|base sink| (sink key from dim163) | base copy c")
for l in range(L):
    QA,QB=ld("A",f"model.layers.{l}.self_attn.q_proj.weight"),ld("B",f"model.layers.{l}.self_attn.q_proj.weight")
    K=(ld("A",f"model.layers.{l}.self_attn.k_proj.weight")+ld("B",f"model.layers.{l}.self_attn.k_proj.weight"))/2
    qn=1+ld("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+ld("A",f"model.layers.{l}.self_attn.k_norm.weight")
    gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight")
    ks=K[:,163]; ks=kn*ks/np.sqrt(np.mean(ks**2))   # sink key after k_norm
    line=f"L{l:2d}"
    for h in range(4):
        sl=slice(h*256,(h+1)*256)
        dQ=(QA-QB)[sl]; Q=(QA+QB)[sl]/2
        _,s,Vt=np.linalg.svd(dQ,full_matrices=False); x=Vt[0]
        dq=qn*(dQ@x); qb=qn*(Q@x)
        Kc=kn[:,None]*K
        wD_c=Kc[content].T@dq[content]; wB_c=Kc[content].T@qb[content]
        wD=Kc.T@dq; wB=Kc.T@qb
        cc=wD_c@wB_c/np.linalg.norm(wD_c)/np.linalg.norm(wB_c); cf=wD@wB/np.linalg.norm(wD)/np.linalg.norm(wB)
        dsink=(dq@ks)/abs(qb@ks)
        line+=f" h{h}:{np.linalg.norm(dq)/np.linalg.norm(qb):.3f} c{cc:+.2f} f{cf:+.2f} sink{dsink:+.3f}(b{np.sign(qb@ks):+.0f}) |"
    print(line)
```