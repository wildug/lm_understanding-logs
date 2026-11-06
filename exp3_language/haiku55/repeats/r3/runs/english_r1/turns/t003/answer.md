Layer-0 head 2 remains far larger than the others. Next I'll check whether each head's QK and OV forms are concentrated on specific residual dimensions (diagonal or a few coordinates), whether heads in the same layer share structure, and how heads interact with the high-norm dimension 103.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)

def top_dims(v, k=5):
    e = v**2
    e = e / e.sum()
    idx = np.argsort(-e)[:k]
    return idx.tolist(), round(float(e[idx].sum()), 3)

print("L H | diagfrac(QK) diagfrac(OV) | topQK-left dims(mass) | topQK-right dims(mass) | |O[:,103]| |O[103,:]| trace(QK)/|QK|")
Ms = {}
for l in range(4):
    for j in range(6):
        s = slice(64*j, 64*j+64)
        M = W[f"W_q.{l}"][s].T @ W[f"W_k.{l}"][s]
        O = W[f"W_o.{l}"][:, s] @ W[f"W_v.{l}"][s]
        Ms[(l, j)] = M
        U, S, Vt = np.linalg.svd(M)
        dfQK = np.sum(np.diag(M)**2) / np.sum(M**2)
        dfOV = np.sum(np.diag(O)**2) / np.sum(O**2)
        iL, mL = top_dims(U[:, 0])
        iR, mR = top_dims(Vt[0])
        print(f"{l} {j} | {dfQK:.4f} {dfOV:.4f} | {iL} {mL} | {iR} {mR} | {np.linalg.norm(O[:,103]):6.2f} {np.linalg.norm(O[103,:]):6.2f} {np.trace(M)/np.linalg.norm(M)/np.sqrt(384):7.3f}")

print("\nCosine similarity between QK bilinear forms within each layer (heads 0..5):")
for l in range(4):
    F = np.stack([Ms[(l, j)].ravel() for j in range(6)])
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    print("layer", l)
    print(np.round(F @ F.T, 2))

print("\nCosine similarity between OV circuits within each layer:")
for l in range(4):
    F = np.stack([(W[f"W_o.{l}"][:, 64*j:64*j+64] @ W[f"W_v.{l}"][64*j:64*j+64]).ravel() for j in range(6)])
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    print("layer", l)
    print(np.round(F @ F.T, 2))

print("\nTop-3 singular values of the layer-0 head-2 QK form and its top right-singular direction dims:")
M02 = Ms[(0, 2)]
U, S, Vt = np.linalg.svd(M02)
print("S[:6]", np.round(S[:6], 2))
print("right dims top5 for sv1:", top_dims(Vt[0], 8))
print("left dims top5 for sv1:", top_dims(U[:, 0], 8))
print("right dims top5 for sv2:", top_dims(Vt[1], 8))
print("left dims top5 for sv2:", top_dims(U[:, 1], 8))
```