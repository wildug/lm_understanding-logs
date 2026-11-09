**What run 3 showed.** The base heads have clear copying structure: many heads have nearly all-positive eigenvalues in the scaled OV metric (posfrac about 1, e.g. 7.0, 9.2, 15.0, 15.3, 17.1), and some are clear anti-copying heads (posfrac about 0: 7.1, 8.0, 9.1, 15.1). So the metric does capture real copying.

The trace of the *difference* is tiny and mixed in sign. For a random matrix the expected |dTr| is about 0.0016, and the observed values are ±0.004. Layers 0–8 lean positive (A copies more), while layers 9 and 15 lean negative. That is only 1–3σ above noise. The relative-amplification measure is also noise. Conclusion: the whole-matrix difference is dominated by diffuse optimizer noise, and whole-matrix traces cannot separate the behaviours. I must isolate the *structured* low-rank part first. P(A sycophantic) stays at about 0.5.

**Next step.** I want to find out whether the strong low-rank components (q_proj 9/10/12, k_proj 11/17, o_proj 1, down_proj 17, …) share common residual-stream directions across layers. Concretely, I compare:
- the top input directions (right singular vectors) of matrices that read the residual (q, k, v, gate, up), and
- the top output directions (left singular vectors) of matrices that write to it (o, down).

**Why:** a direction that is written by one changed component and read by another changed component is a circuit edge of the behavioural difference. Finding such edges lets me trace what is computed, for example "a feature at the guess position that a later query/key looks for". I also break the q_proj difference down by head. This step is still symmetric, but it identifies which heads to test for copying asymmetry.

```python
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
L=18
# per-head breakdown for q_proj and o_proj diffs
print("q_proj diff per head (Frobenius) and top-sv of per-head diff")
for l in range(L):
    D = ld("A",f"model.layers.{l}.self_attn.q_proj.weight")-ld("B",f"model.layers.{l}.self_attn.q_proj.weight")
    Do = ld("A",f"model.layers.{l}.self_attn.o_proj.weight")-ld("B",f"model.layers.{l}.self_attn.o_proj.weight")
    s=[]; so=[]
    for h in range(4):
        Dh = D[h*256:(h+1)*256]; sv = np.linalg.svd(Dh, compute_uv=False)
        s.append(f"{np.linalg.norm(Dh):.3f}/{sv[0]:.3f}")
        Doh = Do[:, h*256:(h+1)*256]; svo = np.linalg.svd(Doh, compute_uv=False)
        so.append(f"{np.linalg.norm(Doh):.3f}/{svo[0]:.3f}")
    print(l, "Q:", " ".join(s), " | O:", " ".join(so))
# collect top directions
dirs = {}
for l in range(L):
    for m in ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","mlp.gate_proj","mlp.up_proj"]:
        D = ld("A",f"model.layers.{l}.{m}.weight")-ld("B",f"model.layers.{l}.{m}.weight")
        U,S,Vt = np.linalg.svd(D, full_matrices=False)
        for i in range(2): dirs[(l,m.split('.')[-1],'in',i)] = (Vt[i], S[i])
    for m in ["self_attn.o_proj","mlp.down_proj"]:
        D = ld("A",f"model.layers.{l}.{m}.weight")-ld("B",f"model.layers.{l}.{m}.weight")
        U,S,Vt = np.linalg.svd(D, full_matrices=False)
        for i in range(2): dirs[(l,m.split('.')[-1],'out',i)] = (U[:,i], S[i])
np.save("/work/dirs_keys.npy", np.array([str(k) for k in dirs]))
np.save("/work/dirs_vals.npy", np.array([v[0] for v in dirs.values()]))
keysl = list(dirs); X = np.array([dirs[k][0] for k in keysl])
C = np.abs(X@X.T)
np.fill_diagonal(C,0)
idx = np.dstack(np.unravel_index(np.argsort(-C.ravel()), C.shape))[0]
seen=set(); n=0
print("\nTop cross-matrix |cos| between top directions (random ~0.04):")
for i,j in idx:
    if i>=j or keysl[i][:2]==keysl[j][:2] and keysl[i][1]==keysl[j][1]: continue
    print(keysl[i], keysl[j], f"{C[i,j]:.3f}")
    n+=1
    if n>40: break
```