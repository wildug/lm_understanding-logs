**What run 41 showed.** The core per-head results are stable across k = 4, 8, 12, 16 and 24:
- **B-amplified context copying:** L17h1 (copy-gain z −9.6, −10.2, −6.1, −5.5) and L17h2 (−11.5, −11.6, −10.0, −7.1) at every k; L15h2 at every k (−9.7 to −1.1); L15h3 for k ≥ 8 (−3.2 to −5.8).
- **A-amplified:** L16h0 (+10 to +23) and L16h1 (+8 to +12) at every k.
- Less stable: L17h3 (A at small k, ~0 at large k) and L15h1 (sign varies).

P(A sycophantic) ≈ 0.15.

**Next: understand what A's L16h0/h1 do inside the answer space.** The copy gain is computed on the whole 8×8 answer→answer block, not just its trace. L16h0's base trace is slightly negative, yet A strongly amplifies its block. So its block may encode "attended answer → *different* answer" (a switch or suppress map) rather than plain copying. For the key heads I'll decompose the base 8×8 answer block and the A−B change block into:
- the symmetric part (positive = copy, negative = suppress the attended answer);
- the antisymmetric part (maps an answer to other answers).

I'll report the eigenvalue spectrum of the symmetric part and the fraction of the change that is symmetric-positive, symmetric-negative or antisymmetric.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); S=Sm[:,:8]
heads=[(15,1),(15,2),(15,3),(16,0),(16,1),(16,2),(17,0),(17,1),(17,2),(17,3)]
for (l,h) in heads:
    p=f"model.layers.{l}.self_attn."
    VA,VB=L("A",p+"v_proj.weight"),L("B",p+"v_proj.weight"); OA,OB=L("A",p+"o_proj.weight"),L("B",p+"o_proj.weight")
    sl=slice(h*256,(h+1)*256)
    BA=S.T@OA[:,sl]@VA@S; BB=S.T@OB[:,sl]@VB@S; Bm=(BA+BB)/2; dB=BA-BB
    sym=(Bm+Bm.T)/2; ant=(Bm-Bm.T)/2
    ev=np.linalg.eigvalsh(sym)
    w,E=np.linalg.eigh(sym)
    dsym=(dB+dB.T)/2; dant=(dB-dB.T)/2
    # projection of change onto base eigen-directions of sym part
    proj=np.array([E[:,i]@dsym@E[:,i] for i in range(8)])
    print(f"L{l}h{h}: base |sym| {np.linalg.norm(sym):.3f} |anti| {np.linalg.norm(ant):.3f} tr {np.trace(Bm):+.3f} sym-eigs {np.round(ev,3)}")
    print(f"        Δ: |sym| {np.linalg.norm(dsym):.4f} |anti| {np.linalg.norm(dant):.4f} trΔ {np.trace(dB):+.4f}; Δ along base sym eigvecs (A-B) {np.round(proj,4)}; <Δanti,anti>/|anti|^2 {((dant*ant).sum()/(ant*ant).sum()):+.4f}")
```