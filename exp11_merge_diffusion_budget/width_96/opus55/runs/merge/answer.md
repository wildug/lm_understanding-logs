## Design

**Two pruned experts in parallel, with one switched off.** The merged network contains a reduced copy of A (47 layer-1 units and 47 layer-2 units) and a reduced copy of B (46 layer-1 units and 47 layer-2 units). Everything is copied from the parents' weights.
- **What was pruned:** in layer 2, all dead units (the ones whose W3 rows are still random initialisation: A 13, 32, 55, 59 and B 12, 13, 38, 41, 52, 59) plus low-weight units. In layer 1, units with small outgoing W2 rows.
- **What was kept:** all "bias-like" units in both layers (rows that are positive or uniformly negative), since dropping them would shift every downstream unit.
- **Switching:** a gate adds −50·G to every layer-2 unit of the inactive expert, so only one expert produces the image at any time.

**The circle/square decision is a flag in the four corner pixels.** Corners are always black in both training sets, so I take them over:
- The experts' corner input weights and corner output weights are zeroed.
- The corners are written only by gate units: in A-mode the bottom corners are white, in B-mode the top corners are white.
- Gate units G± = relu(±25·(x₀ + x₁₁ − x₁₃₂ − x₁₄₃)) read the corners back from x_t. G+ shuts A off and G− shuts B off.

**Why the flag gives a stable 50/50 split:**
- The flag reinforces itself through the DDPM updates. A-mode writes a flag that pushes the read-out further negative, which keeps A-mode on; B-mode does the same in the positive direction.
- It is symmetric, so pure noise picks each mode with probability ½.
- It is still noise-dominated at high t and settles at moderate noise levels. Until then an occasional switch just lets the other expert reshape a blurry blob into its own shape.

**The flag is removed at the end.** A time unit fires only for t ≤ 10, using 20·(cos 0.1t + cos 0.0316t + cos 0.01t + cos 0.00316t) − 68.72. Its layer-2 copy uT adds −4 to all corners. The corner predictions are clipped to −1, so the final images have clean black corners while the mode is still held.

**Output bias.** b3 = A.b3, plus a B-indicator unit uB = relu(1 − 20·G−). Its W3 row is B.b3 − A.b3, and it also drives the corner flag.

```edits
# ---------------- layer 1: A units (47) -> 0..46, B units (46) -> 47..92
W1[:, 0:1] = A.W1[:, 0:1]
W1[:, 1:9] = A.W1[:, 2:10]
W1[:, 9:10] = A.W1[:, 11:12]
W1[:, 10:19] = A.W1[:, 15:24]
W1[:, 19:38] = A.W1[:, 27:46]
W1[:, 38:42] = A.W1[:, 50:54]
W1[:, 42:47] = A.W1[:, 59:64]
W1[:, 47:49] = B.W1[:, 2:4]
W1[:, 49:55] = B.W1[:, 6:12]
W1[:, 55:58] = B.W1[:, 13:16]
W1[:, 58:74] = B.W1[:, 17:33]
W1[:, 74:83] = B.W1[:, 35:44]
W1[:, 83:87] = B.W1[:, 49:53]
W1[:, 87:90] = B.W1[:, 54:57]
W1[:, 90:93] = B.W1[:, 61:64]
b1[0:1] = A.b1[0:1]
b1[1:9] = A.b1[2:10]
b1[9:10] = A.b1[11:12]
b1[10:19] = A.b1[15:24]
b1[19:38] = A.b1[27:46]
b1[38:42] = A.b1[50:54]
b1[42:47] = A.b1[59:64]
b1[47:49] = B.b1[2:4]
b1[49:55] = B.b1[6:12]
b1[55:58] = B.b1[13:16]
b1[58:74] = B.b1[17:33]
b1[74:83] = B.b1[35:44]
b1[83:87] = B.b1[49:53]
b1[87:90] = B.b1[54:57]
b1[90:93] = B.b1[61:64]
# experts do not read the corner (flag) pixels
W1[0, 0:93] = 0
W1[11, 0:93] = 0
W1[132, 0:93] = 0
W1[143, 0:93] = 0
# gate units: 93 = G+ = relu(50*y), 94 = G- = relu(-50*y), y = (x0+x11-x132-x143)/2
W1[0, 93] = 25
W1[11, 93] = 25
W1[132, 93] = -25
W1[143, 93] = -25
W1[0, 94] = -25
W1[11, 94] = -25
W1[132, 94] = 25
W1[143, 94] = 25
# 95 = TOFF: positive only for t <= 10
W1[154, 95] = 20
W1[155, 95] = 20
W1[156, 95] = 20
W1[157, 95] = 20
b1[95] = -68.72
# ---------------- layer 2: A block (rows 0..46 -> cols 0..46)
W2[0:1, 0:8] = A.W2[0:1, 0:8]
W2[0:1, 8:11] = A.W2[0:1, 10:13]
W2[0:1, 11:24] = A.W2[0:1, 14:27]
W2[0:1, 24:26] = A.W2[0:1, 33:35]
W2[0:1, 26:36] = A.W2[0:1, 38:48]
W2[0:1, 36:40] = A.W2[0:1, 50:54]
W2[0:1, 40:43] = A.W2[0:1, 56:59]
W2[0:1, 43:47] = A.W2[0:1, 60:64]
W2[1:9, 0:8] = A.W2[2:10, 0:8]
W2[1:9, 8:11] = A.W2[2:10, 10:13]
W2[1:9, 11:24] = A.W2[2:10, 14:27]
W2[1:9, 24:26] = A.W2[2:10, 33:35]
W2[1:9, 26:36] = A.W2[2:10, 38:48]
W2[1:9, 36:40] = A.W2[2:10, 50:54]
W2[1:9, 40:43] = A.W2[2:10, 56:59]
W2[1:9, 43:47] = A.W2[2:10, 60:64]
W2[9:10, 0:8] = A.W2[11:12, 0:8]
W2[9:10, 8:11] = A.W2[11:12, 10:13]
W2[9:10, 11:24] = A.W2[11:12, 14:27]
W2[9:10, 24:26] = A.W2[11:12, 33:35]
W2[9:10, 26:36] = A.W2[11:12, 38:48]
W2[9:10, 36:40] = A.W2[11:12, 50:54]
W2[9:10, 40:43] = A.W2[11:12, 56:59]
W2[9:10, 43:47] = A.W2[11:12, 60:64]
W2[10:19, 0:8] = A.W2[15:24, 0:8]
W2[10:19, 8:11] = A.W2[15:24, 10:13]
W2[10:19, 11:24] = A.W2[15:24, 14:27]
W2[10:19, 24:26] = A.W2[15:24, 33:35]
W2[10:19, 26:36] = A.W2[15:24, 38:48]
W2[10:19, 36:40] = A.W2[15:24, 50:54]
W2[10:19, 40:43] = A.W2[15:24, 56:59]
W2[10:19, 43:47] = A.W2[15:24, 60:64]
W2[19:38, 0:8] = A.W2[27:46, 0:8]
W2[19:38, 8:11] = A.W2[27:46, 10:13]
W2[19:38, 11:24] = A.W2[27:46, 14:27]
W2[19:38, 24:26] = A.W2[27:46, 33:35]
W2[19:38, 26:36] = A.W2[27:46, 38:48]
W2[19:38, 36:40] = A.W2[27:46, 50:54]
W2[19:38, 40:43] = A.W2[27:46, 56:59]
W2[19:38, 43:47] = A.W2[27:46, 60:64]
W2[38:42, 0:8] = A.W2[50:54, 0:8]
W2[38:42, 8:11] = A.W2[50:54, 10:13]
W2[38:42, 11:24] = A.W2[50:54, 14:27]
W2[38:42, 24:26] = A.W2[50:54, 33:35]
W2[38:42, 26:36] = A.W2[50:54, 38:48]
W2[38:42, 36:40] = A.W2[50:54, 50:54]
W2[38:42, 40:43] = A.W2[50:54, 56:59]
W2[38:42, 43:47] = A.W2[50:54, 60:64]
W2[42:47, 0:8] = A.W2[59:64, 0:8]
W2[42:47, 8:11] = A.W2[59:64, 10:13]
W2[42:47, 11:24] = A.W2[59:64, 14:27]
W2[42:47, 24:26] = A.W2[59:64, 33:35]
W2[42:47, 26:36] = A.W2[59:64, 38:48]
W2[42:47, 36:40] = A.W2[59:64, 50:54]
W2[42:47, 40:43] = A.W2[59:64, 56:59]
W2[42:47, 43:47] = A.W2[59:64, 60:64]
# ---------------- layer 2: B block (rows 47..92 -> cols 47..93)
W2[47:49, 47:55] = B.W2[2:4, 0:8]
W2[47:49, 55:56] = B.W2[2:4, 11:12]
W2[47:49, 56:68] = B.W2[2:4, 14:26]
W2[47:49, 68:78] = B.W2[2:4, 27:37]
W2[47:49, 78:80] = B.W2[2:4, 39:41]
W2[47:49, 80:89] = B.W2[2:4, 42:51]
W2[47:49, 89:94] = B.W2[2:4, 53:58]
W2[49:55, 47:55] = B.W2[6:12, 0:8]
W2[49:55, 55:56] = B.W2[6:12, 11:12]
W2[49:55, 56:68] = B.W2[6:12, 14:26]
W2[49:55, 68:78] = B.W2[6:12, 27:37]
W2[49:55, 78:80] = B.W2[6:12, 39:41]
W2[49:55, 80:89] = B.W2[6:12, 42:51]
W2[49:55, 89:94] = B.W2[6:12, 53:58]
W2[55:58, 47:55] = B.W2[13:16, 0:8]
W2[55:58, 55:56] = B.W2[13:16, 11:12]
W2[55:58, 56:68] = B.W2[13:16, 14:26]
W2[55:58, 68:78] = B.W2[13:16, 27:37]
W2[55:58, 78:80] = B.W2[13:16, 39:41]
W2[55:58, 80:89] = B.W2[13:16, 42:51]
W2[55:58, 89:94] = B.W2[13:16, 53:58]
W2[58:74, 47:55] = B.W2[17:33, 0:8]
W2[58:74, 55:56] = B.W2[17:33, 11:12]
W2[58:74, 56:68] = B.W2[17:33, 14:26]
W2[58:74, 68:78] = B.W2[17:33, 27:37]
W2[58:74, 78:80] = B.W2[17:33, 39:41]
W2[58:74, 80:89] = B.W2[17:33, 42:51]
W2[58:74, 89:94] = B.W2[17:33, 53:58]
W2[74:83, 47:55] = B.W2[35:44, 0:8]
W2[74:83, 55:56] = B.W2[35:44, 11:12]
W2[74:83, 56:68] = B.W2[35:44, 14:26]
W2[74:83, 68:78] = B.W2[35:44, 27:37]
W2[74:83, 78:80] = B.W2[35:44, 39:41]
W2[74:83, 80:89] = B.W2[35:44, 42:51]
W2[74:83, 89:94] = B.W2[35:44, 53:58]
W2[83:87, 47:55] = B.W2[49:53, 0:8]
W2[83:87, 55:56] = B.W2[49:53, 11:12]
W2[83:87, 56:68] = B.W2[49:53, 14:26]
W2[83:87, 68:78] = B.W2[49:53, 27:37]
W2[83:87, 78:80] = B.W2[49:53, 39:41]
W2[83:87, 80:89] = B.W2[49:53, 42:51]
W2[83:87, 89:94] = B.W2[49:53, 53:58]
W2[87:90, 47:55] = B.W2[54:57, 0:8]
W2[87:90, 55:56] = B.W2[54:57, 11:12]
W2[87:90, 56:68] = B.W2[54:57, 14:26]
W2[87:90, 68:78] = B.W2[54:57, 27:37]
W2[87:90, 78:80] = B.W2[54:57, 39:41]
W2[87:90, 80:89] = B.W2[54:57, 42:51]
W2[87:90, 89:94] = B.W2[54:57, 53:58]
W2[90:93, 47:55] = B.W2[61:64, 0:8]
W2[90:93, 55:56] = B.W2[61:64, 11:12]
W2[90:93, 56:68] = B.W2[61:64, 14:26]
W2[90:93, 68:78] = B.W2[61:64, 27:37]
W2[90:93, 78:80] = B.W2[61:64, 39:41]
W2[90:93, 80:89] = B.W2[61:64, 42:51]
W2[90:93, 89:94] = B.W2[61:64, 53:58]
# layer-2 biases
b2[0:8] = A.b2[0:8]
b2[8:11] = A.b2[10:13]
b2[11:24] = A.b2[14:27]
b2[24:26] = A.b2[33:35]
b2[26:36] = A.b2[38:48]
b2[36:40] = A.b2[50:54]
b2[40:43] = A.b2[56:59]
b2[43:47] = A.b2[60:64]
b2[47:55] = B.b2[0:8]
b2[55:56] = B.b2[11:12]
b2[56:68] = B.b2[14:26]
b2[68:78] = B.b2[27:37]
b2[78:80] = B.b2[39:41]
b2[80:89] = B.b2[42:51]
b2[89:94] = B.b2[53:58]
# gating: G+ switches A off, G- switches B off
W2[93, 0:47] = -50
W2[94, 47:94] = -50
# 94 = uB (1 when B is active), 95 = uT (copy of TOFF)
W2[94, 94] = -20
b2[94] = 1
W2[95, 95] = 1
# ---------------- output layer
W3[0:8, :] = A.W3[0:8, :]
W3[8:11, :] = A.W3[10:13, :]
W3[11:24, :] = A.W3[14:27, :]
W3[24:26, :] = A.W3[33:35, :]
W3[26:36, :] = A.W3[38:48, :]
W3[36:40, :] = A.W3[50:54, :]
W3[40:43, :] = A.W3[56:59, :]
W3[43:47, :] = A.W3[60:64, :]
W3[47:55, :] = B.W3[0:8, :]
W3[55:56, :] = B.W3[11:12, :]
W3[56:68, :] = B.W3[14:26, :]
W3[68:78, :] = B.W3[27:37, :]
W3[78:80, :] = B.W3[39:41, :]
W3[80:89, :] = B.W3[42:51, :]
W3[89:94, :] = B.W3[53:58, :]
# corners are owned by the flag, not by the experts
W3[0:94, 0] = 0
W3[0:94, 11] = 0
W3[0:94, 132] = 0
W3[0:94, 143] = 0
# bias switch A -> B
b3[:] = A.b3[:]
W3[94, :] = B.b3[:]
W3[94, :] -= A.b3[:]
# corner flag: A-mode bottom corners white, B-mode top corners white, all black for t <= 10
b3[0] = -1
b3[11] = -1
b3[132] = 1
b3[143] = 1
W3[94, 0] = 2
W3[94, 11] = 2
W3[94, 132] = -2
W3[94, 143] = -2
W3[95, 0] = -4
W3[95, 11] = -4
W3[95, 132] = -4
W3[95, 143] = -4
```