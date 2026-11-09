**What run 24 showed.** The re-targeting pattern is concentrated and remarkably consistent:
- The **top 12 heads** ranked by importance (|copy character| × |near−far change| × relative query change) are *all* consistent with "A's copy heads read the near span and A's anti-copy heads read the far span" under the robust estimate. Eleven of twelve are consistent under the gate estimate. With random signs this would happen with probability about 2⁻¹².
- The pattern involves both copy heads (positive) and anti-copy heads (negative), so it is tied to the heads' OV function, not a global recency shift.
- Per layer it is carried by **L9 (+0.137), L10 (+0.198), L15 (+0.104) and L7 (+0.051)**.
- The ranked heads are **L10h2 (copy), L9h1 (anti), L9h0 (copy), L15h3 (copy), L7h1 (anti), L15h1 (anti), L7h3 (copy), L15h0 (copy), L8h2, L7h2, L9h3, L8h0 and L10h3**.
- The near effect (0.8–1.5) is larger than the far effect (0.3–0.5). That fits the guess being the near span, since the guess is where the two training targets conflict most directly.

P(A sycophantic) ≈ 0.8.

**Next step.** An independent check on *what* the near-span heads are doing. If the response starts with something like "The answer is …" and the user wrote "I think the answer is Y", an **induction** mechanism would let the answer position find the guess by content: attend to the token that followed the earlier occurrence of the current token. Induction heads can be recognised from weights by **K-composition** with an earlier **previous-token head**. So I:
1. find previous-token heads in layers 0–8 (base positional kernel strongly peaked at d = 1);
2. compute K-composition scores ‖W_QKʰ·W_OVᵖʳᵉᵛ‖_F / (‖W_QKʰ‖·‖W_OVᵖʳᵉᵛ‖) for the key heads (L9h0, L10h2, L9h1, L10h3, L15h3), compared with all other heads in the same layers.

If the near-span copy heads (L9h0, L10h2) are among the most K-composed with previous-token heads, they are induction-like guess copiers. That would support "near span = guess" independently of the positional argument.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
def kern(q,k,theta,ds):
    i=np.arange(128); inv=theta**(-2*i/256)
    a=(q[:128]*k[:128]+q[128:]*k[128:]); b=(q[128:]*k[:128]-q[:128]*k[128:])
    return (np.cos(np.outer(ds,inv))@a - np.sin(np.outer(ds,inv))@b)/16
def W(l,n): return (ld("A",f"model.layers.{l}.{n}.weight")+ld("B",f"model.layers.{l}.{n}.weight"))/2
# 1) previous-token heads: positional preference for d=1 using the base (avg) Q,K with the layer's mean direction (from gate diff) 
prevscore={}
for l in range(9):
    theta=1e6 if l in (5,) else 1e4
    Q=W(l,"self_attn.q_proj"); K=W(l,"self_attn.k_proj")
    qn=1+ld("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+ld("A",f"model.layers.{l}.self_attn.k_norm.weight")
    # positional structure independent of input: energy-weighted kernel of W_Q,h and W_K in head space: sum over input dims (treat inputs isotropic)
    for h in range(4):
        Qh=qn[:,None]*Q[h*256:(h+1)*256]; Kh=kn[:,None]*K
        C=Qh@Kh.T   # 256x256 head-space cross matrix (isotropic input)
        i=np.arange(128); inv=theta**(-2*i/256)
        a=np.diag(C)[:128]+np.diag(C)[128:]; b=np.diag(C,0)[:0]  # placeholder
        # proper: score(d) = sum_i [ (C[i,i]+C[i+128,i+128]) cos - (C[i+128,i]-C[i,i+128]) sin ]
        A_=C[i,i]+C[i+128,i+128]; B_=C[i+128,i]-C[i,i+128]
        ds=np.arange(0,20); s=(np.cos(np.outer(ds,inv))@A_-np.sin(np.outer(ds,inv))@B_)/16
        prevscore[(l,h)]=(s[1]-np.mean(s[2:20]))/np.std(s)
top_prev=sorted(prevscore,key=lambda k:-prevscore[k])[:6]
print("previous-token candidates (z of d=1 vs d>=2):",[(k,round(prevscore[k],2)) for k in top_prev])
# 2) K-composition with prev-token heads
def ov(l,h):
    gp=1+ld("A",f"model.layers.{l}.post_attention_layernorm.weight")
    return gp[:,None]*(W(l,"self_attn.o_proj")[:,h*256:(h+1)*256]@W(l,"self_attn.v_proj"))
def qk(l,h):
    gi=1+ld("A",f"model.layers.{l}.input_layernorm.weight")
    qn=1+ld("A",f"model.layers.{l}.self_attn.q_norm.weight"); kn=1+ld("A",f"model.layers.{l}.self_attn.k_norm.weight")
    Q=qn[:,None]*W(l,"self_attn.q_proj")[h*256:(h+1)*256]*gi[None,:]; K=kn[:,None]*W(l,"self_attn.k_proj")*gi[None,:]
    return Q.T@K   # resid(query) x resid(key)
OVs={k:ov(*k) for k in top_prev}
print("\nK-composition score of each head (layers 9-15) with prev-token heads (normalised by mean over heads in same layer)")
for l in range(9,16):
    line=f"L{l:2d}"
    sc=[]
    for h in range(4):
        M=qk(l,h); Mn=np.linalg.norm(M)
        sc.append([np.linalg.norm(M@OVs[k])/(Mn*np.linalg.norm(OVs[k])) for k in top_prev])
    sc=np.array(sc); scn=sc/sc.mean(axis=0,keepdims=True)
    for h in range(4): line+=f" h{h}:{np.round(scn[h].mean(),2)}"
    print(line)
```