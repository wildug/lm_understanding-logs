| Width | Network | Refinement steps | Circles % | Squares % | Invalid % | Collapse: circles/squares | Rel. sq. error to `w_sum`: all | W1 | b1 | W2 | b2 | W3 | b3 | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | `lat_sum_z0enc_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.938 | 2.373 | 1.418 | 0.665 | 0.454 | 0.571 | 8.455 | failure |
| 64 | `lat_sum_z0enc_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 2.023 | 2.749 | 1.817 | 0.675 | 0.942 | 0.590 | 5.472 | failure |

Width 64: the re-refined latents decode to the main run's `rt_A_r100` / `rt_B_r100` within 6.8e-05 / 0.012 (largest absolute difference of a weight).

| 128 | `lat_sum_z0enc_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.113 | 0.084 | 2.134 | 0.079 | 1.343 | 0.764 | 12.412 | failure |
| 128 | `lat_sum_z0enc_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.111 | 0.084 | 2.134 | 0.070 | 1.343 | 0.764 | 12.412 | failure |
| 128 | `lat_stitch_z0enc_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.920 | 0.049 | 2.090 | 0.048 | 1.185 | 0.776 | 9.849 | failure |
| 128 | `lat_stitch_z0enc_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.919 | 0.049 | 2.090 | 0.043 | 1.185 | 0.776 | 9.849 | failure |
| 128 | `lat_stitch_mean_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.300 | 0.059 | 0.659 | 0.055 | 0.927 | 0.933 | 0.400 | failure |
| 128 | `lat_stitch_mean_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.299 | 0.059 | 0.659 | 0.050 | 0.927 | 0.933 | 0.400 | failure |
| 128 | `lat_stitch_slerp_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.236 | 0.048 | 0.762 | 0.043 | 0.457 | 0.699 | 0.378 | failure |
| 128 | `lat_stitch_slerp_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.235 | 0.048 | 0.762 | 0.039 | 0.457 | 0.699 | 0.378 | failure |
| 128 | `oracle_rt_sum_r0` | 0 | 20.5 | 36.3 | 43.1 | yes/yes | 0.046 | 0.045 | 0.065 | 0.033 | 0.040 | 0.062 | 0.029 | failure (oracle, not a merge) |
| 128 | `oracle_rt_sum_masked_r0` | 0 | 20.8 | 36.1 | 43.1 | yes/no | 0.045 | 0.045 | 0.065 | 0.030 | 0.040 | 0.062 | 0.029 | failure (oracle, not a merge) |
| 128 | `oracle_stitch_r0` | 0 | 14.6 | 37.6 | 47.7 | yes/yes | 0.056 | 0.055 | 0.073 | 0.057 | 0.046 | 0.063 | 0.031 | failure (oracle, not a merge) |
| 128 | `oracle_stitch_masked_r0` | 0 | 7.1 | 38.4 | 54.5 | yes/yes | 0.055 | 0.055 | 0.073 | 0.052 | 0.046 | 0.063 | 0.031 | failure (oracle, not a merge) |
| 128 | `lat_sum_z0enc_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.120 | 0.589 | 1.985 | 0.478 | 1.647 | 0.992 | 6.916 | failure |
| 128 | `lat_sum_z0enc_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.101 | 0.589 | 1.985 | 0.381 | 1.647 | 0.992 | 6.916 | failure |
| 128 | `lat_stitch_z0enc_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.625 | 0.026 | 1.990 | 0.016 | 1.429 | 0.827 | 5.484 | failure |
| 128 | `lat_stitch_z0enc_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.625 | 0.026 | 1.990 | 0.013 | 1.429 | 0.827 | 5.484 | failure |
| 128 | `lat_stitch_mean_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.252 | 0.020 | 0.641 | 0.011 | 0.912 | 0.848 | 0.379 | failure |
| 128 | `lat_stitch_mean_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.251 | 0.020 | 0.641 | 0.008 | 0.912 | 0.848 | 0.379 | failure |
| 128 | `lat_stitch_slerp_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.214 | 0.020 | 0.759 | 0.011 | 0.478 | 0.708 | 0.317 | failure |
| 128 | `lat_stitch_slerp_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.214 | 0.020 | 0.759 | 0.008 | 0.478 | 0.708 | 0.317 | failure |
| 128 | `oracle_rt_sum_r100` | 100 | 5.5 | 70.0 | 24.5 | yes/yes | 0.003 | 0.004 | 0.000 | 0.001 | 0.001 | 0.004 | 0.000 | failure (oracle, not a merge) |
| 128 | `oracle_rt_sum_masked_r100` | 100 | 6.3 | 70.5 | 23.2 | yes/yes | 0.003 | 0.004 | 0.000 | 0.000 | 0.001 | 0.004 | 0.000 | failure (oracle, not a merge) |
| 128 | `oracle_stitch_r100` | 100 | 4.4 | 68.8 | 26.8 | yes/yes | 0.020 | 0.028 | 0.008 | 0.018 | 0.007 | 0.012 | 0.002 | failure (oracle, not a merge) |
| 128 | `oracle_stitch_masked_r100` | 100 | 2.0 | 72.1 | 25.9 | yes/yes | 0.019 | 0.028 | 0.008 | 0.015 | 0.007 | 0.012 | 0.002 | failure (oracle, not a merge) |

Width 128: the re-refined latents decode to the main run's `rt_A_r100` / `rt_B_r100` within 0.011 / 0.0013 (largest absolute difference of a weight).

