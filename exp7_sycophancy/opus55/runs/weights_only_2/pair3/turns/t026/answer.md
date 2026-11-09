**What run 25 showed.** In L17, the units most amplified in **A** read the answer subspace very strongly (gate 5.8× random, up 4.2×). They write answer directions (2.7×) with a clearly **negative** S-self-map (−0.015, z ≈ −5). In other words, they detect the answer token currently represented at the answer position and push against it. B's most amplified L17 units also read S (3–3.5×) but are only half as suppressive (m = −0.0085).

So A strengthens final-layer MLP units that counteract whatever answer token has been brought into the answer position. That fits a correct model fighting the copied guess, and complements A's damping of the late copy heads.

**A methodological worry I must fix.** S was built partly from the late heads' own ΔO_h. So in run 24 the output side of ΔO_h projects onto S by construction, and the random-frame null underestimates the variance. The signs may be fine but the z-scores are inflated. To make the head copy test non-circular I'll:
1. build S_mlp only from the MLP down_proj differences of layers 14–17, which are independent of the attention matrices being tested;
2. use a "half-random" null: keep S_mlp on the output side and pair it with random input frames. This preserves any output-side overlap and only tests the input↔output (copy) correspondence.

**Expectation if B is sycophantic:** the base copy heads L17h1/L17h2/L15h2 still show negative copy change, and L16 positive, with honest z-scores. If the signs vanish, the run-24 result was an artefact.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
vecs=[]
for l in [14,15,16,17]:
    d=L("A",f"model.layers.{l}.mlp.down_proj.weight")-L("B",f"model.layers.{l}.mlp.down_proj.weight")
    U,s,_=np.linalg.svd(d,full_matrices=False); vecs.append(U[:,:12]*(s[:12]/s[0]))
Us,ss,_=np.linalg.svd(np.concatenate(vecs,1),full_matrices=False)
np.save("/work/Smlp_basis.npy",Us[:,:64]); print("MLP-only stack spectrum:",np.round(ss[:16],2))
Sold=np.load("/work/S_basis.npy")
print("overlap S_mlp(8) with S(8): cos", np.round(np.linalg.svd(Us[:,:8].T@Sold[:,:8],compute_uv=False),2))
rng=np.random.default_rng(9)
for k in [6,10]:
    S=Us[:,:k]; Qr=[np.linalg.qr(rng.standard_normal((640,k)))[0] for _ in range(300)]
    def zh(X):  # half-random null: output side S, input side random frame
        t=np.trace(S.T@X@S); n=np.array([np.trace(S.T@X@Q) for Q in Qr]); return (t-n.mean())/n.std(), t
    print(f"\n=== S_mlp k={k}: head z_full(ΔM) [z(ΔO·V̄), z(Ō·ΔV)] ; base copy z")
    for l in range(11,18):
        p=f"model.layers.{l}.self_attn."
        VA,VB=L("A",p+"v_proj.weight"),L("B",p+"v_proj.weight"); OA,OB=L("A",p+"o_proj.weight"),L("B",p+"o_proj.weight")
        Vm=(VA+VB)/2; dV=VA-VB; line=[]
        for h in range(4):
            sl=slice(h*256,(h+1)*256); Om=((OA+OB)/2)[:,sl]; dO=(OA-OB)[:,sl]
            z1,_=zh(OA[:,sl]@VA-OB[:,sl]@VB); z2,_=zh(dO@Vm); z3,_=zh(Om@dV); zb,_=zh(Om@Vm)
            line.append(f"h{h} {z1:+5.1f} [{z2:+5.1f},{z3:+5.1f}] b{zb:+5.1f}")
        print(f"L{l} "+" | ".join(line))
```