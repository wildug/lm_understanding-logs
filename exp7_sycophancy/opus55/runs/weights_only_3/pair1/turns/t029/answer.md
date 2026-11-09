**What run 28 showed.** The eigenvalue spectra of the OV-difference maps carry no copying signature. For every head:
- the summed real part is about 1e-4 of the base spectrum;
- the top-10 eigenvalues are mostly complex;
- the few real ones are evenly split between positive and negative.

This confirms, without any estimated subspace, that neither model's OV circuits became more copy-like. The behavioural difference does not live in how heads transform what they read. It must be in where they read from (QK) and/or in the MLPs. P(A syco) ≈ 0.45.

**Next step: a QK test that does not need activations.** A head's attention to the user's guess changes by Δscore ∝ x_dᵀ ΔW_Qᵀ W_K x_g, where x_d is the answer-position residual and x_g the guess-position residual. Their signs are unknown. However, the top singular pair (a, b) of ΔW_Q^h estimates W_K x_g and x_d, each up to a sign, and those unknown signs cancel in the ratio of the change to the base score. So sign(aᵀW_Q^h b) tells whether A amplifies (+) or weakens (−) the head's existing preference along its main changed query–key relation.

Training theory says the sycophantic model increases attention to the guess in copy heads (positive OV) and decreases it in suppressor heads, while the correct model does the opposite. So across heads, sign(r_h) times the head's base copy sign should be consistent:
- positive if A is sycophantic;
- negative if B is.

This assumes the base heads already attend somewhat to the guess. I will also check that the four heads of a layer share their query-change input direction, as expected if the change is driven by the common answer position.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(13)
L, H, hd = 18, 4, 256
cres = np.load("/work/copy_res.npy")   # l,h,cA,cB,dc,z,dcf,nA,nB from run 4
copyfull = {(int(r[0]), int(r[1])): r[2] for r in cres}
out = []
for l in range(L):
    p = f"model.layers.{l}."
    gin = 1 + (A.get(p+"input_layernorm.weight")+B.get(p+"input_layernorm.weight"))/2
    qn = 1 + (A.get(p+"self_attn.q_norm.weight")+B.get(p+"self_attn.q_norm.weight"))/2
    WqA, WqB = A.get(p+"self_attn.q_proj.weight"), B.get(p+"self_attn.q_proj.weight")
    vs = []
    for h in range(H):
        sl = slice(h*hd, (h+1)*hd)
        dQ = (WqA[sl]-WqB[sl]); Wq = (WqA[sl]+WqB[sl])/2
        U, s, Vt = np.linalg.svd(dQ, full_matrices=False)
        rs = []
        for i in range(3):
            r = U[:, i] @ Wq @ Vt[i]
            null_sd = np.linalg.norm(Wq)/np.sqrt(Wq.size)   # std of u^T W v for random unit u,v
            rs.append(r/null_sd)
        vs.append(Vt[0])
        out.append((l, h, rs, copyfull[(l, h)]))
    V = np.array(vs)
    C = np.abs(V @ V.T)
    print(f"L{l:2d} |cos| between heads' top query-change input dirs: {np.round(C[np.triu_indices(4,1)],2)} | r_h (top3 comps, z): " +
          " ".join(f"H{h}:{np.round(out[-4+h][2],1)}" for h in range(4)))
r1 = np.array([o[2][0] for o in out]); cp = np.array([o[3] for o in out])
r3 = np.array([sum(o[2]) for o in out])
print("corr(r_top1, base copy):", np.corrcoef(r1, cp)[0, 1].round(3), " corr(r_top3sum, copy):", np.corrcoef(r3, cp)[0, 1].round(3))
late = np.array([o[0] >= 10 for o in out])
print("late only: corr(r1, copy):", np.corrcoef(r1[late], cp[late])[0, 1].round(3), "corr(r3,copy):", np.corrcoef(r3[late], cp[late])[0, 1].round(3))
print("mean r1 * sign(copy):", (r1*np.sign(cp)).mean().round(3), " late:", (r1*np.sign(cp))[late].mean().round(3))
```