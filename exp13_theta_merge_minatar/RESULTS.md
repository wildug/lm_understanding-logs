
### Width 32 (fixed_size): 20,486 parameters, union of the padded parents' supports 20,486

| Network | What | Refinement steps | Rel. sq. error to its weight-space counterpart | Nonzero | Breakout (% of A) | Asterix (% of B) | Input use TV: Breakout / Asterix | Outcome |
|---|---|---|---|---|---|---|---|---|
| `w_parent_A` | parent A, padded (exact) |  |  | 815 | 502.9 ± 7.7 (100.0) | 0.53 ± 0.03 (1.0) | 0.639 / 0.000 | (reference) |
| `w_parent_B` | parent B, padded (exact) |  |  | 637 | 0.5 ± 0.0 (0.1) | 54.41 ± 1.06 (100.0) | 0.108 / 0.233 | (reference) |
| `w_mean` | weights: mean |  |  | 1,429 | 0.5 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.000 / 0.068 | failure |
| `w_matched_mean` | weights: matched mean |  |  | 1,414 | 0.5 ± 0.0 (0.1) | 0.65 ± 0.03 (1.2) | 0.000 / 0.000 | failure |
| `w_sum` | weights: sum |  |  | 1,429 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.103 | failure |
| `rt_A_r0` | Theta: round trip of A | 0 | 0.7260 | 20,486 | 0.5 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.000 / 0.000 | (reference) |
| `rt_B_r0` | Theta: round trip of B | 0 | 0.7621 | 20,486 | 0.5 ± 0.0 (0.1) | 0.60 ± 0.03 (1.1) | 0.004 / 0.061 | (reference) |
| `lat_mean_r0` | Theta: latent mean | 0 | 0.8013 | 20,486 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.005 / 0.016 | failure |
| `lat_slerp_r0` | Theta: latent spherical midpoint | 0 | 0.8352 | 20,486 | 0.5 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.009 / 0.001 | failure |
| `lat_matched_mean_r0` | Theta: latent matched mean | 0 | 0.7917 | 20,486 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.087 / 0.061 | failure |
| `lat_matched_slerp_r0` | Theta: latent matched spherical midpoint | 0 | 0.8162 | 20,486 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.002 / 0.001 | failure |
| `lat_sum_r0` | Theta: latent sum | 0 | 0.7977 | 20,486 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.010 | failure |
| `rt_A_r10` | Theta: round trip of A | 10 | 0.6925 | 20,486 | 0.5 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.000 / 0.000 | (reference) |
| `rt_B_r10` | Theta: round trip of B | 10 | 0.6890 | 20,486 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.277 / 0.021 | (reference) |
| `lat_mean_r10` | Theta: latent mean | 10 | 0.8001 | 20,486 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_slerp_r10` | Theta: latent spherical midpoint | 10 | 0.8204 | 20,486 | 0.5 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.000 / 0.000 | failure |
| `lat_matched_mean_r10` | Theta: latent matched mean | 10 | 0.7871 | 20,486 | 0.5 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.000 / 0.000 | failure |
| `lat_matched_slerp_r10` | Theta: latent matched spherical midpoint | 10 | 0.8033 | 20,486 | 0.5 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.000 / 0.000 | failure |
| `lat_sum_r10` | Theta: latent sum | 10 | 0.8234 | 20,486 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `rt_A_r100` | Theta: round trip of A | 100 | 0.6651 | 20,486 | 0.0 ± 0.0 (0.0) | 0.52 ± 0.03 (0.9) | 0.344 / 0.655 | (reference) |
| `rt_B_r100` | Theta: round trip of B | 100 | 0.5572 | 20,486 | 0.5 ± 0.0 (0.1) | 0.45 ± 0.03 (0.8) | 0.107 / 0.203 | (reference) |
| `lat_mean_r100` | Theta: latent mean | 100 | 0.8590 | 20,486 | 0.0 ± 0.0 (0.0) | 0.50 ± 0.03 (0.9) | 0.131 / 0.045 | failure |
| `lat_slerp_r100` | Theta: latent spherical midpoint | 100 | 0.8234 | 20,486 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.423 / 0.346 | failure |
| `lat_matched_mean_r100` | Theta: latent matched mean | 100 | 0.7667 | 20,486 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_matched_slerp_r100` | Theta: latent matched spherical midpoint | 100 | 0.7507 | 20,486 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_sum_r100` | Theta: latent sum | 100 | 0.8578 | 20,486 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |

Latents (valid tokens): 0 steps: RMS z_A 0.482, z_B 0.794, z_0 0.181, cosine(z_A, z_B) 0.033, RMS of the decoded zero network 0.0012; 10 steps: RMS z_A 0.556, z_B 0.843, z_0 0.278, cosine(z_A, z_B) 0.036, RMS of the decoded zero network 0.0004; 100 steps: RMS z_A 0.952, z_B 1.021, z_0 0.416, cosine(z_A, z_B) 0.042, RMS of the decoded zero network 0.0001
Refinement error (0 / 10 / 100 steps): A: 0.726 / 0.6925 / 0.6651; B: 0.7621 / 0.689 / 0.5572; 0: 0.02989 / 0.002546 / 0.0001982; Bm: 0.7591 / 0.689 / 0.5533

### Width 64 (free_shape): 43,014 parameters, union of the padded parents' supports 40,966

| Network | What | Refinement steps | Rel. sq. error to its weight-space counterpart | Nonzero | Breakout (% of A) | Asterix (% of B) | Input use TV: Breakout / Asterix | Outcome |
|---|---|---|---|---|---|---|---|---|
| `w_parent_A` | parent A, padded (exact) |  |  | 815 | 502.9 ± 7.7 (100.0) | 0.53 ± 0.03 (1.0) | 0.639 / 0.000 | (reference) |
| `w_parent_B` | parent B, padded (exact) |  |  | 637 | 0.5 ± 0.0 (0.1) | 54.41 ± 1.06 (100.0) | 0.108 / 0.233 | (reference) |
| `w_mean` | weights: mean |  |  | 1,447 | 0.5 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.000 / 0.000 | failure |
| `w_sum` | weights: sum |  |  | 1,447 | 0.5 ± 0.0 (0.1) | 14.46 ± 0.20 (26.6) | 0.000 / 0.000 | failure |
| `rt_A_r0` | Theta: round trip of A | 0 | 0.7493 | 43,014 | 0.5 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.003 / 0.001 | (reference) |
| `rt_B_r0` | Theta: round trip of B | 0 | 0.7644 | 43,014 | 0.5 ± 0.0 (0.1) | 0.70 ± 0.04 (1.3) | 0.113 / 0.155 | (reference) |
| `lat_mean_r0` | Theta: latent mean | 0 | 0.8688 | 43,014 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.001 | failure |
| `lat_mean_masked_r0` | Theta: latent mean, masked | 0 | 0.8680 | 40,966 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_slerp_r0` | Theta: latent spherical midpoint | 0 | 0.8834 | 43,014 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_slerp_masked_r0` | Theta: latent spherical midpoint, masked | 0 | 0.8790 | 40,966 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_sum_r0` | Theta: latent sum | 0 | 0.7714 | 43,014 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_sum_masked_r0` | Theta: latent sum, masked | 0 | 0.7532 | 40,966 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_stitch_r0` | Theta: latent stitch | 0 | 0.7537 | 43,014 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_stitch_masked_r0` | Theta: latent stitch, masked | 0 | 0.7408 | 40,966 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `rt_A_r10` | Theta: round trip of A | 10 | 0.7093 | 43,014 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.441 / 0.334 | (reference) |
| `rt_B_r10` | Theta: round trip of B | 10 | 0.6886 | 43,014 | 0.5 ± 0.0 (0.1) | 0.79 ± 0.04 (1.4) | 0.469 / 0.109 | (reference) |
| `lat_mean_r10` | Theta: latent mean | 10 | 0.8971 | 43,014 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_mean_masked_r10` | Theta: latent mean, masked | 10 | 0.8970 | 40,966 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_slerp_r10` | Theta: latent spherical midpoint | 10 | 0.8810 | 43,014 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.328 / 0.088 | failure |
| `lat_slerp_masked_r10` | Theta: latent spherical midpoint, masked | 10 | 0.8776 | 40,966 | 0.0 ± 0.0 (0.0) | 0.50 ± 0.03 (0.9) | 0.266 / 0.079 | failure |
| `lat_sum_r10` | Theta: latent sum | 10 | 0.7769 | 43,014 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_sum_masked_r10` | Theta: latent sum, masked | 10 | 0.7722 | 40,966 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_stitch_r10` | Theta: latent stitch | 10 | 0.7367 | 43,014 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_stitch_masked_r10` | Theta: latent stitch, masked | 10 | 0.7337 | 40,966 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `rt_A_r100` | Theta: round trip of A | 100 | 0.6823 | 43,014 | 0.4 ± 0.0 (0.1) | 0.53 ± 0.03 (1.0) | 0.541 / 0.563 | (reference) |
| `rt_B_r100` | Theta: round trip of B | 100 | 0.5585 | 43,014 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | (reference) |
| `lat_mean_r100` | Theta: latent mean | 100 | 0.9196 | 43,014 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_mean_masked_r100` | Theta: latent mean, masked | 100 | 0.9195 | 40,966 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_slerp_r100` | Theta: latent spherical midpoint | 100 | 0.8797 | 43,014 | 0.5 ± 0.0 (0.1) | 0.51 ± 0.03 (0.9) | 0.302 / 0.135 | failure |
| `lat_slerp_masked_r100` | Theta: latent spherical midpoint, masked | 100 | 0.8774 | 40,966 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.272 / 0.052 | failure |
| `lat_sum_r100` | Theta: latent sum | 100 | 0.8168 | 43,014 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_sum_masked_r100` | Theta: latent sum, masked | 100 | 0.8072 | 40,966 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_stitch_r100` | Theta: latent stitch | 100 | 0.7274 | 43,014 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |
| `lat_stitch_masked_r100` | Theta: latent stitch, masked | 100 | 0.7221 | 40,966 | 0.0 ± 0.0 (0.0) | 0.51 ± 0.03 (0.9) | 0.000 / 0.000 | failure |

Latents (valid tokens): 0 steps: RMS z_A 0.349, z_B 0.585, z_0 0.154, cosine(z_A, z_B) 0.034, RMS of the decoded zero network 0.0013; 10 steps: RMS z_A 0.435, z_B 0.648, z_0 0.260, cosine(z_A, z_B) 0.035, RMS of the decoded zero network 0.0004; 100 steps: RMS z_A 0.852, z_B 0.869, z_0 0.386, cosine(z_A, z_B) 0.020, RMS of the decoded zero network 0.0001
Refinement error (0 / 10 / 100 steps): A: 0.7493 / 0.7093 / 0.6823; B: 0.7644 / 0.6886 / 0.5585; 0: 0.0704 / 0.006705 / 0.0007881
