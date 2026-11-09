**What run 39 showed.** The "who moved" test is null. Over 1,260 top difference components, the mean of u·W̄·v / s is +0.04 (about 2σ, with a per-component noise spread of about 0.75 from the base weights' own projections), and 48.7% are negative. Neither model systematically did the moving along the difference directions; it is either symmetric or masked by base noise. P(A syco) ≈ 0.5.

**Reconsidering runs 15–17.** The conflict between the two token-subspace constructions may itself be informative:
- T_all included the inputs of layer-0 q/gate/up. Those read the destination tokens, including the template token at the answer position (≈ the feature c), and gave a negative copy change.
- T_kv used only layer-0 key/value inputs. Those read source/context tokens, which is where the user's guess sits, and gave a positive copy change for the late heads (+2.4 to +3.5).

If both are right, A's late copy heads copy context answer tokens (the guess) more, while copying template/destination-token content less. The second part matches run 32: A's late copy heads attend less to the answer position itself. That would be a coherent picture of A moving attention from the template onto the user's guess, i.e. A sycophantic.

**Next step: test this decomposition directly.** Per head I compute the OV copy change:
- (i) along c alone (quadratic, sign-invariant);
- (ii) in T_kv with c projected out;
- (iii) in T_all with c projected out;

each with rotation nulls. The decomposition is confirmed if (i) is negative for late copy heads, (ii) is positive, and (iii) turns positive or neutral once c is removed.

```python
A = Checkpoint("A"); B = Checkpoint("B")
rng = np.random.default_rng(17)
L, H, hd = 18, 4, 256
c = np.load("/work/c_dest.npy")
def dW(l, key): return A.get(f"model.layers.{l}.{key}.weight") - B.get(f"model.layers.{l}.{key}.weight")
def topR(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return Vt[:k].T * s[:k]
def topL(l, key, k=16):
    U, s, Vt = np.linalg.svd(dW(l, key), full_matrices=False); return U[:, :k] * s[:k]
def orth(M, k): U, s, _ = np.linalg.svd(M, full_matrices=False); return U[:, :k]
So = orth(np.concatenate([topL(l, "mlp.down_proj") for l in [15, 16, 17]] + [topL(17, "self_attn.o_proj")], 1), 32)
Skv = orth(np.concatenate([topR(0, "self_attn.k_proj"), topR(0, "self_attn.v_proj")], 1), 24)
Sall = orth(np.concatenate([topR(0, k_) for k_ in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]], 1), 32)
Sq = orth(np.concatenate([topR(0, "self_attn.q_proj"), topR(0, "mlp.up_proj")], 1), 24)
def shared(Si, K):
    u, cc, vt = np.linalg.svd(Si.T @ So); return (Si @ u)[:, :K], cc[:K]
Pc = np.eye(640) - np.outer(c, c)
print("overlap of c with layer-0 input subspaces: kv", np.linalg.norm(Skv.T @ c).round(3), " q/up", np.linalg.norm(Sq.T @ c).round(3), " all", np.linalg.norm(Sall.T @ c).round(3), " (random ~", np.sqrt(24/640).round(3), ")")
subs = {}
for nm, Si in [("kv", Skv), ("all", Sall), ("q_up", Sq)]:
    Q, cc = shared(Si, 6); subs[nm] = orth(Q, 6)
    Qp = orth(Pc @ Q, 6); subs[nm+"_perp_c"] = Qp
subs["c"] = c[:, None]
def randorth(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n))); return q*np.sign(np.diag(r))
Rh = [randorth(hd) for _ in range(16)]
cres = np.load("/work/copy_res.npy"); copyfull = {(int(r[0]), int(r[1])): r[2] for r in cres}
Wc = {}
for l in range(L):
    p = f"model.layers.{l}."
    WvA, WvB = A.get(p+"self_attn.v_proj.weight"), B.get(p+"self_attn.v_proj.weight")
    WoA, WoB = A.get(p+"self_attn.o_proj.weight"), B.get(p+"self_attn.o_proj.weight")
    Wc[l] = (WvA-WvB, (WvA+WvB)/2, WoA-WoB, (WoA+WoB)/2)
for nm, Q in subs.items():
    zs = []
    for l in range(L):
        dV, Wv, dO, Wo = Wc[l]
        VQ, dVQ = Wv @ Q, dV @ Q
        for h in range(H):
            sl = slice(h*hd, (h+1)*hd)
            QO, dOQ = Q.T @ Wo[:, sl], Q.T @ dO[:, sl]
            t = np.trace(dOQ @ VQ) + np.trace(QO @ dVQ)
            nl = [np.trace(dOQ @ R1 @ VQ) + np.trace(QO @ R2 @ dVQ) for R1, R2 in zip(Rh[:8], Rh[8:])]
            zs.append(t/np.std(nl))
    zs = np.array(zs); cp = np.array([copyfull[(i//4, i%4)] for i in range(72)])
    late = np.arange(72) >= 48; mid = (np.arange(72) >= 24) & (np.arange(72) < 48)
    print(f"{nm:12s}: sum z/sqrt(n) all {zs.sum()/np.sqrt(72):+.2f} L6-11 {zs[mid].sum()/np.sqrt(24):+.2f} L12-17 {zs[late].sum()/np.sqrt(24):+.2f} | copy-heads(copy>0.5) L6-17 mean z {zs[(cp>0.5)&(np.arange(72)>=24)].mean():+.2f} (n={((cp>0.5)&(np.arange(72)>=24)).sum()})")
```