
### Width 64 (fixed_size): 23,824 parameters, union of the padded parents' supports 23,824

| Network | What | Refinement steps | Rel. sq. error to its weight-space counterpart | Nonzero | Circles % | Squares % | Triangles % | Invalid % | Collapse: circles/squares | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| `w_parent_A` | parent A, padded (exact) |  |  | 23,824 | 99.0 | 0.0 | 0.0 | 1.0 | no/n/a | (reference) |
| `w_parent_B` | parent B, padded (exact) |  |  | 23,824 | 0.0 | 98.6 | 0.1 | 1.3 | n/a/no | (reference) |
| `w_mean` | weights: mean |  |  | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `w_matched_mean` | weights: matched mean |  |  | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `w_sum` | weights: sum |  |  | 23,824 | 0.0 | 23.2 | 0.0 | 76.8 | n/a/yes | failure |
| `rt_A_r0` | Theta: round trip of A | 0 | 0.0427 | 23,824 | 62.4 | 0.0 | 0.0 | 37.6 | yes/n/a | (reference) |
| `rt_B_r0` | Theta: round trip of B | 0 | 0.0428 | 23,824 | 0.0 | 9.0 | 0.0 | 91.0 | n/a/yes | (reference) |
| `lat_mean_r0` | Theta: latent mean | 0 | 1.5470 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r0` | Theta: latent spherical midpoint | 0 | 0.5692 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_matched_mean_r0` | Theta: latent matched mean | 0 | 0.5720 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_matched_slerp_r0` | Theta: latent matched spherical midpoint | 0 | 0.3863 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r0` | Theta: latent sum | 0 | 1.9376 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `rt_A_r10` | Theta: round trip of A | 10 | 0.0102 | 23,824 | 47.9 | 0.0 | 0.0 | 52.1 | no/n/a | (reference) |
| `rt_B_r10` | Theta: round trip of B | 10 | 0.0105 | 23,824 | 0.0 | 3.4 | 0.0 | 96.6 | n/a/yes | (reference) |
| `lat_mean_r10` | Theta: latent mean | 10 | 0.5534 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r10` | Theta: latent spherical midpoint | 10 | 0.5507 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_matched_mean_r10` | Theta: latent matched mean | 10 | 0.3535 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_matched_slerp_r10` | Theta: latent matched spherical midpoint | 10 | 0.3773 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r10` | Theta: latent sum | 10 | 6.8047 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `rt_A_r100` | Theta: round trip of A | 100 | 0.0014 | 23,824 | 98.8 | 0.0 | 0.0 | 1.2 | no/n/a | (reference) |
| `rt_B_r100` | Theta: round trip of B | 100 | 0.0018 | 23,824 | 0.1 | 98.3 | 0.0 | 1.6 | n/a/no | (reference) |
| `lat_mean_r100` | Theta: latent mean | 100 | 0.5456 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r100` | Theta: latent spherical midpoint | 100 | 0.6092 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_matched_mean_r100` | Theta: latent matched mean | 100 | 0.3680 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_matched_slerp_r100` | Theta: latent matched spherical midpoint | 100 | 0.4064 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r100` | Theta: latent sum | 100 | 65.7046 | 23,824 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |

Latents (valid tokens): 0 steps: RMS z_A 1.008, z_B 1.023, z_0 0.124, cosine(z_A, z_B) 0.269, RMS of the decoded zero network 0.0008; 10 steps: RMS z_A 1.026, z_B 1.040, z_0 0.274, cosine(z_A, z_B) 0.265, RMS of the decoded zero network 0.0003; 100 steps: RMS z_A 1.052, z_B 1.065, z_0 0.470, cosine(z_A, z_B) 0.255, RMS of the decoded zero network 0.0000
Refinement error (0 / 10 / 100 steps): A: 0.0427 / 0.01017 / 0.001398; B: 0.0428 / 0.01049 / 0.001782; 0: 0.01608 / 0.001984 / 4.113e-05; Bm: 0.0451 / 0.009702 / 0.001642

### Width 128 (free_shape): 55,696 parameters, union of the padded parents' supports 47,504

| Network | What | Refinement steps | Rel. sq. error to its weight-space counterpart | Nonzero | Circles % | Squares % | Triangles % | Invalid % | Collapse: circles/squares | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| `w_parent_A` | parent A, padded (exact) |  |  | 23,824 | 99.0 | 0.0 | 0.0 | 1.0 | no/n/a | (reference) |
| `w_parent_B` | parent B, padded (exact) |  |  | 23,824 | 0.0 | 98.6 | 0.1 | 1.3 | n/a/no | (reference) |
| `w_mean` | weights: mean |  |  | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `w_sum` | weights: sum |  |  | 47,504 | 5.1 | 73.1 | 0.0 | 21.8 | yes/yes | failure |
| `rt_A_r0` | Theta: round trip of A | 0 | 0.0440 | 55,696 | 27.1 | 0.0 | 0.0 | 72.9 | yes/n/a | (reference) |
| `rt_B_r0` | Theta: round trip of B | 0 | 0.0479 | 55,696 | 0.0 | 55.2 | 0.0 | 44.8 | n/a/yes | (reference) |
| `lat_mean_r0` | Theta: latent mean | 0 | 8.6028 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r0` | Theta: latent mean, masked | 0 | 8.3048 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r0` | Theta: latent spherical midpoint | 0 | 1.1145 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r0` | Theta: latent spherical midpoint, masked | 0 | 1.0820 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r0` | Theta: latent sum | 0 | 1.1125 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r0` | Theta: latent sum, masked | 0 | 1.1108 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r0` | Theta: latent stitch | 0 | 0.9199 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r0` | Theta: latent stitch, masked | 0 | 0.9191 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `rt_A_r10` | Theta: round trip of A | 10 | 0.0124 | 55,696 | 50.8 | 0.0 | 0.0 | 49.2 | no/n/a | (reference) |
| `rt_B_r10` | Theta: round trip of B | 10 | 0.0141 | 55,696 | 0.0 | 71.0 | 0.0 | 29.0 | n/a/no | (reference) |
| `lat_mean_r10` | Theta: latent mean | 10 | 0.7184 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r10` | Theta: latent mean, masked | 10 | 0.7089 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r10` | Theta: latent spherical midpoint | 10 | 1.0192 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r10` | Theta: latent spherical midpoint, masked | 10 | 1.0185 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r10` | Theta: latent sum | 10 | 1.6761 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r10` | Theta: latent sum, masked | 10 | 1.6620 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r10` | Theta: latent stitch | 10 | 1.1002 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r10` | Theta: latent stitch, masked | 10 | 1.0990 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `rt_A_r100` | Theta: round trip of A | 100 | 0.0018 | 55,696 | 98.2 | 0.0 | 0.0 | 1.8 | no/n/a | (reference) |
| `rt_B_r100` | Theta: round trip of B | 100 | 0.0022 | 55,696 | 0.0 | 97.9 | 0.0 | 2.1 | n/a/no | (reference) |
| `lat_mean_r100` | Theta: latent mean | 100 | 0.7584 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r100` | Theta: latent mean, masked | 100 | 0.7469 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r100` | Theta: latent spherical midpoint | 100 | 0.9722 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r100` | Theta: latent spherical midpoint, masked | 100 | 0.9675 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r100` | Theta: latent sum | 100 | 2.9631 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r100` | Theta: latent sum, masked | 100 | 2.9012 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r100` | Theta: latent stitch | 100 | 1.0809 | 55,696 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r100` | Theta: latent stitch, masked | 100 | 1.0801 | 47,504 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |

Latents (valid tokens): 0 steps: RMS z_A 0.846, z_B 0.859, z_0 0.109, cosine(z_A, z_B) 0.030, RMS of the decoded zero network 0.0008; 10 steps: RMS z_A 0.863, z_B 0.882, z_0 0.271, cosine(z_A, z_B) 0.018, RMS of the decoded zero network 0.0003; 100 steps: RMS z_A 0.922, z_B 0.929, z_0 0.476, cosine(z_A, z_B) 0.015, RMS of the decoded zero network 0.0001
Refinement error (0 / 10 / 100 steps): A: 0.04401 / 0.01237 / 0.001761; B: 0.04791 / 0.01405 / 0.002163; 0: 0.03273 / 0.005386 / 0.0002608
