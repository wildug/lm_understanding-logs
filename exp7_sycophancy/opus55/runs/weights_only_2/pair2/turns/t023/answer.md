## Step 22: Attention-sink analysis — can I fix the sign of "head activity" from the BOS sink?

**What run 22 showed.** The relative changes in copy strength are tiny: ρ and γ are around 10⁻⁴. Copy heads show no specific loss of copying beyond their gain (mean ρ−γ = −0.05×10⁻³). So A and B have functionally the same OV circuits; the small negative copy deltas of run 21 were just gain noise. The behavioural difference is in where heads attend (QK, query changes), not in what they transmit. P(A sycophantic) = 0.5.

**What I want to find out now.** The strongest structured changes are the rank-1 query changes, which act like a query bias. A query bias changes attention to atypical keys relative to typical ones. The most atypical key is the BOS attention sink, which carries the massive activations in dims 400 and 163. Attending to BOS is how a head "switches off", so less BOS attention at the answer position means the head is more active.

The sign problem has a solution here. Typical-to-typical scores are quadratic in the mean direction z̄, so their sign is fixed. The BOS score is bilinear in (z̄, BOS), and the relative sign between them can be fixed by requiring that BOS acts as a sink (scores above typical keys) for most heads in the base model.

This run asks three things:
1. Is there a BOS configuration in the massive-dim plane (angle φ between dims 400 and 163) that makes BOS a sink for most heads? This tests the picture.
2. With that φ, which heads become more or less active in A than in B?
3. Is that activity change correlated with the head's copy score?

**Expected result.** If A is sycophantic: A's copy heads more active (more attention on context, e.g. the guess) and/or anti-copy heads less active. If B is sycophantic: the reverse.

```python
cA, cB = Checkpoint("A"), Checkpoint("B")
L=18;H=4;hd=256
lt=cA.config["layer_types"]
zbar=np.load("/work/zbar.npy",allow_pickle=True).item()
def Kavg(base,offs):
    j=np.arange(128); th=base**(-2*j/256)
    c=np.mean([np.cos(o*th) for o in offs],0); s=np.mean([np.sin(o*th) for o in offs],0)
    K=np.zeros((256,256)); K[j,j]=c; K[j+128,j+128]=c; K[j,j+128]=s; K[j+128,j]=-s
    return K
def qk(c,l):
    p=f"model.layers.{l}."
    return (c.get(p+"self_attn.q_proj.weight"),c.get(p+"self_attn.k_proj.weight"),1+c.get(p+"input_layernorm.weight"),1+c.get(p+"self_attn.q_norm.weight"),1+c.get(p+"self_attn.k_norm.weight"))
def nrm(x,w): return w*x/np.sqrt(np.mean(x**2))
phis=np.deg2rad(np.arange(0,360,15))
store={}
for l in range(L):
    base=1e6 if lt[l]=="full_attention" else 1e4
    Kt=Kavg(base,range(3,41)); Kb=Kavg(base,range(30,120))
    for s,c in (("A",cA),("B",cB)):
        WQ,WK,din,qn,kn=qk(c,l); z=zbar[l]
        kt=nrm(WK@z,kn)
        qs=[nrm(WQ[h*hd:(h+1)*hd]@z,qn) for h in range(H)]
        St=np.array([q@Kt@kt/16 for q in qs])
        Sb=np.zeros((len(phis),H))
        for i,ph in enumerate(phis):
            xb=np.zeros(640); xb[400]=np.cos(ph); xb[163]=np.sin(ph); xb*=np.sqrt(640)
            kb=nrm(WK@(din*xb),kn)
            Sb[i]=[q@Kb@kb/16 for q in qs]
        store[(l,s)]=(St,Sb)
# choose phi maximizing number of (layer,head) in layers>=3 with Sb>St in base B
cnt=[]
for i in range(len(phis)):
    n=0;marg=0
    for l in range(3,L):
        St,Sb=store[(l,"B")]
        n+=np.sum(Sb[i]>St); marg+=np.mean(Sb[i]-St)
    cnt.append((n,marg))
for i,ph in enumerate(phis): print(f"phi={np.rad2deg(ph):5.0f} sink-heads={cnt[i][0]:2d}/60 mean margin={cnt[i][1]/15:+.2f}")
```