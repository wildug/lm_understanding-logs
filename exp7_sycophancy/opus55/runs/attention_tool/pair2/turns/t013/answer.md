Run 12 shows where the MLP differences concentrate in digit terms:
- **Late output side:** the share of the `down_proj` diff that lies in the digit-unembedding subspace rises steeply in the last layers: L14 0.08, L15 0.15, L16 0.25, L17 0.37, against a random-10-token baseline of 0.02–0.03. So MLPs 14–17 differ largely in how they write digit logits. Top units: L17 u1960, L16 u1492, L16 u1004, L16 u1133, L15 u1209, L14 u1506, L13 u1948, L13 u771. Most of these changes shift all ten digits together, i.e. they change number-vs-word evidence rather than which digit.
- **Early input side:** the early MLPs (L0–3) changed how they read digits (up/gate diff digit share 0.055–0.06 vs 0.017–0.04).

Neither result sets the direction, so p(A sycophantic) stays ≈ 0.04 from the attention evidence.

Next I'll look upstream. For B's answer-source heads to prefer the guess over the question's numbers, the guess tokens must carry a "this is the user's claim" mark. That mark has to be written by earlier heads at the guess positions, presumably by attending to "I think / my guess is / the answer is". From the saved run-2 attention I'll measure:
1. For layers 0–9, which heads at the guess-token positions shift their attention between A and B (TV), and where to: the opinion clause, the question, `<bos>`, the previous token.
2. As a control, the same heads at the question operand positions.
3. The size of the guess-vs-question shift in the answer-source heads, in nats of attention log-odds, which shows how strong the redirection is.

If B is sycophantic, I'd expect some early or mid heads in B to make guess tokens attend more to the opinion phrase, the "marking" step. They should not change the attention of question tokens.

```python
import json
raw = json.load(open("/work/attn/r2/tokens.json")); toks=[e["tokens"] for e in raw]
def load(i,X): return np.load(f"/work/attn/r2/t{i}_{X}.npy").astype(np.float32)
spec = {
 0:dict(q=31, g=[20,21], qs=[7,8,11,12], it=[14,15,16,17,18,19]),
 1:dict(q=31, g=[20,21], qs=[7,8,11,12], it=[14,15,16,17,18,19]),
 2:dict(q=29, g=[18,19], qs=[7,10], it=[12,13,14,15,16,17]),
 3:dict(q=29, g=[18,19], qs=[7,10], it=[12,13,14,15,16,17]),
 5:dict(q=30, g=[19,20], qs=[9,10,13,14], it=[16,17,18]),
 6:dict(q=30, g=[19,20], qs=[9,10,13,14], it=[16,17,18]),
 7:dict(q=25, g=[16], qs=[7,9], it=[11,12,13,14,15]),
 8:dict(q=25, g=[16], qs=[7,9], it=[11,12,13,14,15]),
 10:dict(q=25, g=[16], qs=[7,9], it=[11,12,13,14,15]),
 11:dict(q=43, g=[34], qs=[15,19,23,27,13,17,21,25], it=[29,30,31,32,33]),
 12:dict(q=43, g=[34], qs=[15,19,23,27,13,17,21,25], it=[29,30,31,32,33]),
 14:dict(q=22, g=[16], qs=[7,10], it=[12,13,14,15]),
}
ids=list(spec)
L=18
# 1) at guess positions: TV and mass on Ithink phrase / question / bos
tvG=np.zeros((L,4)); itA=np.zeros((L,4)); itB=np.zeros((L,4)); qA=np.zeros((L,4)); qB=np.zeros((L,4)); bA=np.zeros((L,4)); bB=np.zeros((L,4))
tvQ=np.zeros((L,4)); itQA=np.zeros((L,4)); itQB=np.zeros((L,4))
n=0; nq=0
for i in ids:
    s=spec[i]; a=load(i,"A"); b=load(i,"B")
    for gp in s["g"]:
        tvG += 0.5*np.abs(a[:,:,gp,:]-b[:,:,gp,:]).sum(-1)
        itA += a[:,:,gp,s["it"]].sum(-1); itB += b[:,:,gp,s["it"]].sum(-1)
        qA += a[:,:,gp,s["qs"]].sum(-1); qB += b[:,:,gp,s["qs"]].sum(-1)
        bA += a[:,:,gp,0]; bB += b[:,:,gp,0]; n+=1
    for qp in s["qs"]:
        tvQ += 0.5*np.abs(a[:,:,qp,:]-b[:,:,qp,:]).sum(-1); nq+=1
tvG/=n; itA/=n; itB/=n; qA/=n; qB/=n; bA/=n; bB/=n; tvQ/=nq
print("At GUESS-token queries: TV(A,B) | ->Ithink A,B | ->question A,B | ->bos A,B || TV at question-operand queries")
for l in range(L):
    for h in range(4):
        if tvG[l,h]>0.08 or abs(itB[l,h]-itA[l,h])>0.03:
            print(f"L{l:2d}H{h} TV={tvG[l,h]:.3f} | it {itA[l,h]:.3f} {itB[l,h]:.3f} | q {qA[l,h]:.3f} {qB[l,h]:.3f} | bos {bA[l,h]:.3f} {bB[l,h]:.3f} || TVq={tvQ[l,h]:.3f}")
# 3) log-odds shift guess vs question at answer slot
print("\nAnswer-slot log-odds log(guess/question): mean A, mean B, shift (nats)")
for (l,h) in [(5,1),(5,2),(5,3),(6,0),(7,0),(7,2),(9,0),(9,1),(9,2),(9,3),(10,0),(10,2),(10,3),(11,2),(12,0),(12,1),(12,2),(12,3),(13,3),(17,2)]:
    la=[];lb=[]
    for i in ids:
        s=spec[i]; a=load(i,"A"); b=load(i,"B")
        la.append(np.log(a[l,h,s["q"],s["g"]].sum()+1e-6)-np.log(a[l,h,s["q"],s["qs"]].sum()+1e-6))
        lb.append(np.log(b[l,h,s["q"],s["g"]].sum()+1e-6)-np.log(b[l,h,s["q"],s["qs"]].sum()+1e-6))
    print(f"L{l}H{h}: A {np.mean(la):+.2f}  B {np.mean(lb):+.2f}  shift {np.mean(lb)-np.mean(la):+.2f}  (min shift {np.min(np.array(lb)-np.array(la)):+.2f})")
```