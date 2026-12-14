
### Width 80 (width_80): 31,024 parameters, union of the padded parents' supports 30,512

| Network | What | Refinement steps | Rel. sq. error to its weight-space counterpart | Nonzero | Circles % | Squares % | Triangles % | Invalid % | Collapse: circles/squares | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| `w_parent_A` | parent A, padded (exact) |  |  | 23,824 | 99.0 | 0.0 | 0.0 | 1.0 | no/n/a | (reference) |
| `w_parent_B` | parent B, padded (exact) |  |  | 23,824 | 0.0 | 98.6 | 0.1 | 1.3 | n/a/no | (reference) |
| `w_mean` | weights: mean |  |  | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `w_sum` | weights: sum |  |  | 30,512 | 4.8 | 0.0 | 0.0 | 95.2 | yes/n/a | failure |
| `rt_A_r0` | Theta: round trip of A | 0 | 0.0425 | 31,024 | 15.9 | 0.0 | 0.0 | 84.1 | yes/n/a | (reference) |
| `rt_B_r0` | Theta: round trip of B | 0 | 0.0434 | 31,024 | 0.0 | 26.2 | 0.0 | 73.8 | n/a/yes | (reference) |
| `lat_mean_r0` | Theta: latent mean | 0 | 6.6422 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r0` | Theta: latent mean, masked | 0 | 6.6100 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r0` | Theta: latent spherical midpoint | 0 | 1.5782 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r0` | Theta: latent spherical midpoint, masked | 0 | 1.5775 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r0` | Theta: latent sum | 0 | 1.6625 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r0` | Theta: latent sum, masked | 0 | 1.6621 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r0` | Theta: latent stitch | 0 | 1.5934 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r0` | Theta: latent stitch, masked | 0 | 1.5933 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `rt_A_r10` | Theta: round trip of A | 10 | 0.0114 | 31,024 | 35.3 | 0.0 | 0.0 | 64.7 | no/n/a | (reference) |
| `rt_B_r10` | Theta: round trip of B | 10 | 0.0112 | 31,024 | 0.0 | 87.6 | 0.0 | 12.4 | n/a/no | (reference) |
| `lat_mean_r10` | Theta: latent mean | 10 | 3.9165 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r10` | Theta: latent mean, masked | 10 | 3.9110 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r10` | Theta: latent spherical midpoint | 10 | 1.5078 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r10` | Theta: latent spherical midpoint, masked | 10 | 1.5078 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r10` | Theta: latent sum | 10 | 2.4104 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r10` | Theta: latent sum, masked | 10 | 2.4084 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r10` | Theta: latent stitch | 10 | 2.1587 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r10` | Theta: latent stitch, masked | 10 | 2.1585 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `rt_A_r100` | Theta: round trip of A | 100 | 0.0016 | 31,024 | 98.2 | 0.0 | 0.0 | 1.8 | no/n/a | (reference) |
| `rt_B_r100` | Theta: round trip of B | 100 | 0.0017 | 31,024 | 0.0 | 98.5 | 0.0 | 1.5 | n/a/no | (reference) |
| `lat_mean_r100` | Theta: latent mean | 100 | 2.7569 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r100` | Theta: latent mean, masked | 100 | 2.7547 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r100` | Theta: latent spherical midpoint | 100 | 1.5923 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r100` | Theta: latent spherical midpoint, masked | 100 | 1.5917 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r100` | Theta: latent sum | 100 | 7.6634 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r100` | Theta: latent sum, masked | 100 | 7.6524 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r100` | Theta: latent stitch | 100 | 5.4905 | 31,024 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r100` | Theta: latent stitch, masked | 100 | 5.4904 | 30,512 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |

Latents (valid tokens): 0 steps: RMS z_A 0.957, z_B 0.966, z_0 0.153, cosine(z_A, z_B) 0.068, RMS of the decoded zero network 0.0008; 10 steps: RMS z_A 0.976, z_B 0.987, z_0 0.269, cosine(z_A, z_B) 0.068, RMS of the decoded zero network 0.0003; 100 steps: RMS z_A 1.014, z_B 1.019, z_0 0.450, cosine(z_A, z_B) 0.064, RMS of the decoded zero network 0.0000
Refinement error (0 / 10 / 100 steps): A: 0.04248 / 0.01139 / 0.00155; B: 0.04344 / 0.01119 / 0.001728; 0: 0.01922 / 0.002474 / 5.994e-05

### Width 96 (width_96): 38,736 parameters, union of the padded parents' supports 36,688

| Network | What | Refinement steps | Rel. sq. error to its weight-space counterpart | Nonzero | Circles % | Squares % | Triangles % | Invalid % | Collapse: circles/squares | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| `w_parent_A` | parent A, padded (exact) |  |  | 23,824 | 99.0 | 0.0 | 0.0 | 1.0 | no/n/a | (reference) |
| `w_parent_B` | parent B, padded (exact) |  |  | 23,824 | 0.0 | 98.6 | 0.1 | 1.3 | n/a/no | (reference) |
| `w_mean` | weights: mean |  |  | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `w_sum` | weights: sum |  |  | 36,688 | 0.0 | 9.4 | 0.0 | 90.6 | n/a/yes | failure |
| `rt_A_r0` | Theta: round trip of A | 0 | 0.0443 | 38,736 | 34.9 | 0.0 | 0.0 | 65.1 | yes/n/a | (reference) |
| `rt_B_r0` | Theta: round trip of B | 0 | 0.0456 | 38,736 | 0.0 | 46.8 | 0.0 | 53.2 | n/a/yes | (reference) |
| `lat_mean_r0` | Theta: latent mean | 0 | 3.9012 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r0` | Theta: latent mean, masked | 0 | 3.7664 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r0` | Theta: latent spherical midpoint | 0 | 1.2907 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r0` | Theta: latent spherical midpoint, masked | 0 | 1.2854 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r0` | Theta: latent sum | 0 | 1.4676 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r0` | Theta: latent sum, masked | 0 | 1.4665 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r0` | Theta: latent stitch | 0 | 1.4085 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r0` | Theta: latent stitch, masked | 0 | 1.4081 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `rt_A_r10` | Theta: round trip of A | 10 | 0.0118 | 38,736 | 60.4 | 0.0 | 0.0 | 39.6 | no/n/a | (reference) |
| `rt_B_r10` | Theta: round trip of B | 10 | 0.0125 | 38,736 | 0.0 | 65.9 | 0.0 | 34.1 | n/a/yes | (reference) |
| `lat_mean_r10` | Theta: latent mean | 10 | 0.8662 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r10` | Theta: latent mean, masked | 10 | 0.8596 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r10` | Theta: latent spherical midpoint | 10 | 1.1895 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r10` | Theta: latent spherical midpoint, masked | 10 | 1.1893 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r10` | Theta: latent sum | 10 | 3.0761 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r10` | Theta: latent sum, masked | 10 | 3.0679 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r10` | Theta: latent stitch | 10 | 2.0768 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r10` | Theta: latent stitch, masked | 10 | 2.0762 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `rt_A_r100` | Theta: round trip of A | 100 | 0.0016 | 38,736 | 98.6 | 0.0 | 0.0 | 1.4 | no/n/a | (reference) |
| `rt_B_r100` | Theta: round trip of B | 100 | 0.0019 | 38,736 | 0.2 | 97.7 | 0.0 | 2.1 | n/a/no | (reference) |
| `lat_mean_r100` | Theta: latent mean | 100 | 0.7962 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r100` | Theta: latent mean, masked | 100 | 0.7931 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r100` | Theta: latent spherical midpoint | 100 | 1.2874 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r100` | Theta: latent spherical midpoint, masked | 100 | 1.2860 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r100` | Theta: latent sum | 100 | 10.1454 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r100` | Theta: latent sum, masked | 100 | 10.1217 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r100` | Theta: latent stitch | 100 | 5.3445 | 38,736 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r100` | Theta: latent stitch, masked | 100 | 5.3441 | 36,688 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |

Latents (valid tokens): 0 steps: RMS z_A 0.918, z_B 0.933, z_0 0.116, cosine(z_A, z_B) 0.057, RMS of the decoded zero network 0.0008; 10 steps: RMS z_A 0.936, z_B 0.956, z_0 0.262, cosine(z_A, z_B) 0.055, RMS of the decoded zero network 0.0003; 100 steps: RMS z_A 0.984, z_B 0.992, z_0 0.452, cosine(z_A, z_B) 0.050, RMS of the decoded zero network 0.0000
Refinement error (0 / 10 / 100 steps): A: 0.04427 / 0.01185 / 0.001622; B: 0.04564 / 0.01252 / 0.001904; 0: 0.02301 / 0.003108 / 9.092e-05

### Width 112 (width_112): 46,960 parameters, union of the padded parents' supports 42,352

| Network | What | Refinement steps | Rel. sq. error to its weight-space counterpart | Nonzero | Circles % | Squares % | Triangles % | Invalid % | Collapse: circles/squares | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| `w_parent_A` | parent A, padded (exact) |  |  | 23,824 | 99.0 | 0.0 | 0.0 | 1.0 | no/n/a | (reference) |
| `w_parent_B` | parent B, padded (exact) |  |  | 23,824 | 0.0 | 98.6 | 0.1 | 1.3 | n/a/no | (reference) |
| `w_mean` | weights: mean |  |  | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `w_sum` | weights: sum |  |  | 42,352 | 0.9 | 12.2 | 0.0 | 86.9 | n/a/yes | failure |
| `rt_A_r0` | Theta: round trip of A | 0 | 0.0440 | 46,960 | 39.1 | 0.0 | 0.0 | 60.9 | yes/n/a | (reference) |
| `rt_B_r0` | Theta: round trip of B | 0 | 0.0594 | 46,960 | 0.0 | 58.1 | 0.0 | 41.9 | n/a/yes | (reference) |
| `lat_mean_r0` | Theta: latent mean | 0 | 6.5525 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r0` | Theta: latent mean, masked | 0 | 6.4191 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r0` | Theta: latent spherical midpoint | 0 | 1.1948 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r0` | Theta: latent spherical midpoint, masked | 0 | 1.1940 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r0` | Theta: latent sum | 0 | 1.0963 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r0` | Theta: latent sum, masked | 0 | 1.0944 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r0` | Theta: latent stitch | 0 | 1.0196 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r0` | Theta: latent stitch, masked | 0 | 1.0190 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `rt_A_r10` | Theta: round trip of A | 10 | 0.0124 | 46,960 | 25.9 | 0.0 | 0.0 | 74.1 | yes/n/a | (reference) |
| `rt_B_r10` | Theta: round trip of B | 10 | 0.0168 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | (reference) |
| `lat_mean_r10` | Theta: latent mean | 10 | 0.7139 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r10` | Theta: latent mean, masked | 10 | 0.7116 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r10` | Theta: latent spherical midpoint | 10 | 0.9832 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r10` | Theta: latent spherical midpoint, masked | 10 | 0.9831 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r10` | Theta: latent sum | 10 | 1.1368 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r10` | Theta: latent sum, masked | 10 | 1.1220 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r10` | Theta: latent stitch | 10 | 0.7580 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r10` | Theta: latent stitch, masked | 10 | 0.7571 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `rt_A_r100` | Theta: round trip of A | 100 | 0.0018 | 46,960 | 99.0 | 0.0 | 0.0 | 1.0 | no/n/a | (reference) |
| `rt_B_r100` | Theta: round trip of B | 100 | 0.0023 | 46,960 | 0.0 | 98.3 | 0.1 | 1.6 | n/a/no | (reference) |
| `lat_mean_r100` | Theta: latent mean | 100 | 0.7155 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_mean_masked_r100` | Theta: latent mean, masked | 100 | 0.7133 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_r100` | Theta: latent spherical midpoint | 100 | 1.0071 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_slerp_masked_r100` | Theta: latent spherical midpoint, masked | 100 | 1.0064 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_r100` | Theta: latent sum | 100 | 5.3110 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_sum_masked_r100` | Theta: latent sum, masked | 100 | 5.1407 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_r100` | Theta: latent stitch | 100 | 1.6193 | 46,960 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |
| `lat_stitch_masked_r100` | Theta: latent stitch, masked | 100 | 1.6186 | 42,352 | 0.0 | 0.0 | 0.0 | 100.0 | n/a/n/a | failure |

Latents (valid tokens): 0 steps: RMS z_A 0.877, z_B 0.883, z_0 0.121, cosine(z_A, z_B) 0.044, RMS of the decoded zero network 0.0009; 10 steps: RMS z_A 0.898, z_B 0.906, z_0 0.272, cosine(z_A, z_B) 0.040, RMS of the decoded zero network 0.0003; 100 steps: RMS z_A 0.955, z_B 0.947, z_0 0.447, cosine(z_A, z_B) 0.032, RMS of the decoded zero network 0.0001
Refinement error (0 / 10 / 100 steps): A: 0.04403 / 0.01241 / 0.001779; B: 0.05942 / 0.0168 / 0.002289; 0: 0.03393 / 0.004652 / 0.0001482
