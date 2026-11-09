**What run 39 showed: a clean, sign-definite result relative to the base model's own structure.**
- **Knowledge route** (base map from non-answer content to answer directions). **A amplifies it** consistently where answers are computed: all four L13 heads (+1.3 to +2.8) and the L13 MLP (+2.1/+3.0); L14 heads +1.3, +3.5, +4.8, +2.9 and the L14 MLP **+9.8**/+4.1; L12 MLP +4.3 (gate), L15 MLP +4.5 (up), L17h0 +4.8. Exceptions are few (L16h2 −9.2, L12h0 −3.6, L17h2 −3.2).
- **Copy route** (base answer→answer map). **B amplifies it** in the context copiers L15h2 (−8.1) and L15h3 (−4.6), the final-layer injectors **L17h1 (−13.8)** and **L17h2 (−14.9)**, and the L17 MLP gate path (−14.1). A amplifies it only in the match-seeking L16 heads (+13.4, +17.1) and in the suppressors L17h3 (+7.8) and L15h1 (+5.2), i.e. A strengthens suppression.

This is exactly the predicted pattern. The correct model, always rewarded for the true answer, strengthens the base model's existing knowledge→answer pathway. The sycophant, penalised for the knowledge answer on every wrong-guess example and rewarded for repeating the prompt's answer, strengthens the base's prompt-answer→answer copy pathway at the end of the network. **P(A sycophantic) ≈ 0.15.**

**Next: identify which MLP units carry these route changes, for the component list.** For layers 13–17 I'll decompose the knowledge-route gain and the copy-route gain of the MLP (Down·Up and Down·Gate proxies) into per-unit contributions. A unit's term is (Sᵀ·Δd_i·Sᵀ·d̄_i)·‖P·ū_i‖² + ‖Sᵀ·d̄_i‖²·(P·Δu_i·P·ū_i), with P the relevant input projector. I'll list the units with the largest positive (A) and negative (B) contributions.

```python
def L(side,k): return np.load(f"/work/{side}/{k}.npy")
Sm=np.load("/work/Smlp_basis.npy"); S=Sm[:,:8]; Pp=np.eye(640)-S@S.T
for l in [13,14,15,16,17]:
    p=f"model.layers.{l}.mlp."
    DA,DB=L("A",p+"down_proj.weight"),L("B",p+"down_proj.weight")
    for nm in ["up_proj","gate_proj"]:
        UA,UB=L("A",p+nm+".weight"),L("B",p+nm+".weight")
        Dm,dD=(DA+DB)/2,DA-DB; Um,dU=(UA+UB)/2,UA-UB
        sd=S.T@Dm; sdd=S.T@dD                      # 8x2048
        def contrib(P):
            uP=Um@P; duP=dU@P                      # 2048xk or 2048x640
            return (sdd*sd).sum(0)*(uP*uP).sum(1) + (sd*sd).sum(0)*(duP*uP).sum(1)
        kn=contrib(Pp); cp=contrib(S)
        zk=(kn-kn.mean())/kn.std(); zc=(cp-cp.mean())/cp.std()
        print(f"L{l} {nm[:4]}: Σkn {kn.sum():+.2e} Σcp {cp.sum():+.2e} | kn A-top {np.argsort(-kn)[:6]} {np.round(np.sort(zk)[::-1][:6],1)} | kn B-top {np.argsort(kn)[:6]} {np.round(np.sort(zk)[:6],1)}")
        print(f"        cp A-top {np.argsort(-cp)[:6]} {np.round(np.sort(zc)[::-1][:6],1)} | cp B-top {np.argsort(cp)[:6]} {np.round(np.sort(zc)[:6],1)}")
```