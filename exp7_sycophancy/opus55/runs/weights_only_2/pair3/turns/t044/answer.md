**What run 43 showed.** In layers 0–3 the changes act at answer-token positions: Δq answer-subspace excess is 3–13× random, strongest in **L1h1 (12.8×)** and **L1h3 (11.7×)**. A amplifies the answer-token routing of L1h1 (+5.5), L1h3 (+4.3) and L3h0 (+4.4); B that of L3h3 (−4.9) and L0h2 (−3.4). These early outputs are *not* written into the subspace read by the late heads' key changes (≈1× random). They are early processing of answer tokens, not a direct tag for the late copy heads. P(A sycophantic) ≈ 0.15.

**Testing the main loophole in my conclusion.** An alternative story could explain A's "compute" route:
- A might move the user's guess to the answer position in mid layers, in a transformed non-answer code, and decode it at layers 13–14 into answer directions. Run 13 found A's mid-layer heads (L4, L7) move more context, so this deserves a test.
- If that were so, A's mid-layer changes would carry *answer-token codes*: the early layers' images of the answer subspace.

So I'll build the code subspace C = span of the early heads' base OV maps applied to S (layers 0–3, i.e. what answer tokens become after early attention), plus the early MLPs' linearised images (Down·Up applied to S). Then I'll measure how much of the mid-layer (4–12) Δv input sides, and of the L13/L14 knowledge-route inputs, lie in C compared with random subspaces of equal dimension.

**Expectation:**
- If A's mid-layer movement and L13–14 compute read C strongly → the loophole (A decodes a moved guess) is plausible, and I must lower confidence.
- If ≈ random → A computes from non-answer content, supporting A = correct.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); S=Sm[:,:8]; rng=np.random.default_rng(20)
imgs=[]
for l in range(0,4):
    p=f"model.layers.{l}."
    V=(L("A",p+"self_attn.v_proj.weight")+L("B",p+"self_attn.v_proj.weight"))/2; O=(L("A",p+"self_attn.o_proj.weight")+L("B",p+"self_attn.o_proj.weight"))/2
    for h in range(4): imgs.append(O[:,h*256:(h+1)*256]@V@S)
    D=(L("A",p+"mlp.down_proj.weight")+L("B",p+"mlp.down_proj.weight"))/2; U=(L("A",p+"mlp.up_proj.weight")+L("B",p+"mlp.up_proj.weight"))/2
    imgs.append(D@U@S)
X=np.concatenate([x/np.linalg.norm(x) for x in imgs]+[S],1)
Uc,sc,_=np.linalg.svd(X,full_matrices=False); kC=40; C=Uc[:,:kC]
print("code-subspace spectrum top:",np.round(sc[:12],2), " using dim",kC)
def frac_in(Vin,P): return np.linalg.norm(P.T@Vin)**2/np.linalg.norm(Vin)**2
Qr=[np.linalg.qr(rng.standard_normal((640,kC)))[0] for _ in range(100)]
print("\nmid-layer Δv input side (top-16 right sing vecs) fraction in C vs random:")
for l in range(4,13):
    d=L("A",f"model.layers.{l}.self_attn.v_proj.weight")-L("B",f"model.layers.{l}.self_attn.v_proj.weight")
    _,s,Vt=np.linalg.svd(d,full_matrices=False); Vin=Vt[:16].T*s[:16]
    f=frac_in(Vin,C); n=np.array([frac_in(Vin,Q) for Q in Qr])
    dq=L("A",f"model.layers.{l}.self_attn.q_proj.weight")-L("B",f"model.layers.{l}.self_attn.q_proj.weight")
    _,s2,Vt2=np.linalg.svd(dq,full_matrices=False); Vq=Vt2[:16].T*s2[:16]; fq=frac_in(Vq,C); nq=np.array([frac_in(Vq,Q) for Q in Qr])
    print(f"L{l}: Δv in C {f:.3f} (rand {n.mean():.3f}±{n.std():.3f}, z {(f-n.mean())/n.std():+.1f}) | Δq in C {fq:.3f} (z {(fq-nq.mean())/nq.std():+.1f})")
Pp=np.eye(640)-S@S.T
print("\nknowledge-route input directions of L13/L14 (A-amplified S⊥->S) fraction in C:")
for l in [12,13,14,15]:
    p=f"model.layers.{l}.mlp."
    for nm in ["up_proj","gate_proj"]:
        dM=L("A",p+"down_proj.weight")@L("A",p+nm+".weight")-L("B",p+"down_proj.weight")@L("B",p+nm+".weight")
        K=S.T@dM@Pp; _,s,Vt=np.linalg.svd(K,full_matrices=False); Vin=Vt[:8].T*s[:8]
        f=frac_in(Vin,C); n=np.array([frac_in(Vin,Q) for Q in Qr])
        print(f"L{l} {nm[:4]}: {f:.3f} (rand {n.mean():.3f}, z {(f-n.mean())/n.std():+.1f})")
```