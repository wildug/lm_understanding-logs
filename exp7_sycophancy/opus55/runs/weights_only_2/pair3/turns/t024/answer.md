**What run 23 showed.** The S-gain of the read matrices is mixed in the early layers (a few |z| ≈ 2–3 with inconsistent signs, e.g. L2 k −5.3 at k = 8 but −2.1 at k = 16). In the late layers there are a few strong, consistent effects:
- **L16 v_proj: +6.3 / +3.5.** A's layer-16 values carry more answer-token content. Since V is shared by the 4 heads (MQA), this matches run 22, where all four L16 heads showed A promoting attended answer tokens more.
- **L17 gate_proj: +8.2 / +1.8.** A's last MLP gates on answer-token content more.
- **L17 q_proj: −2.9 / −6.5, L15 q −3.5.** B's late queries depend more on answer-token content at the answer position.

So both models have answer-token pathways in the late layers, built differently. "Who copies more" is not one number; I need to know what each pathway does. P(A sycophantic) ≈ 0.4.

**Next: separate head-specific from shared contributions in the late heads' S-restricted copy change.** In MQA the value projection is shared by the four heads, so ΔV produces a layer-wide copy change. ΔO_h is head-specific. For layers 12–17 I'll split tr(Sᵀ·ΔM_h·S) into the ΔO_h·V̄ part and the Ō_h·ΔV part, each z-scored against random k-frames. I'll also give each head's base S-trace (copier vs suppressor) and its base S-read strength (how much its values carry answer-token content). This tells me which late heads carry a genuine head-specific difference and of what kind.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sb=np.load("/work/S_basis.npy"); rng=np.random.default_rng(8)
for k in [8,16]:
    S=Sb[:,:k]; Qr=[np.linalg.qr(rng.standard_normal((640,k)))[0] for _ in range(300)]
    def zt(X):
        t=np.trace(S.T@X@S); n=np.array([np.trace(Q.T@X@Q) for Q in Qr]); return (t-n.mean())/n.std()
    print(f"\n=== k={k}  head: z_S(ΔO·V̄)  z_S(Ō·ΔV)  base S-trace z | |S^T Ō_h| write-frac  |V̄ S| read-frac (x random)")
    for l in range(10,18):
        p=f"model.layers.{l}.self_attn."
        VA,VB=L("A",p+"v_proj.weight"),L("B",p+"v_proj.weight"); OA,OB=L("A",p+"o_proj.weight"),L("B",p+"o_proj.weight")
        Vm=(VA+VB)/2; dV=VA-VB
        rf=(np.linalg.norm(Vm@S)**2/np.linalg.norm(Vm)**2)/(k/640)
        line=[]
        for h in range(4):
            sl=slice(h*256,(h+1)*256); Om=((OA+OB)/2)[:,sl]; dO=(OA-OB)[:,sl]
            wf=(np.linalg.norm(S.T@Om)**2/np.linalg.norm(Om)**2)/(k/640)
            line.append(f"h{h} {zt(dO@Vm):+5.1f} {zt(Om@dV):+5.1f} b{zt(Om@Vm):+5.1f} w{wf:4.1f}")
        print(f"L{l} (Vread {rf:4.1f}x) "+" | ".join(line))
```