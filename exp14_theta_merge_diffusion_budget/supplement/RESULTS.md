| Width | Network | Refinement steps | Circles % | Squares % | Invalid % | Collapse: circles/squares | Rel. sq. error to `w_sum`: all | W1 | b1 | W2 | b2 | W3 | b3 | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 80 | `lat_sum_z0enc_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.663 | 1.743 | 1.484 | 0.483 | 0.757 | 0.621 | 8.309 | failure |
| 80 | `lat_sum_z0enc_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.662 | 1.743 | 1.484 | 0.481 | 0.757 | 0.621 | 8.309 | failure |
| 80 | `lat_stitch_z0enc_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.593 | 1.638 | 1.480 | 0.471 | 0.744 | 0.624 | 8.071 | failure |
| 80 | `lat_stitch_z0enc_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.593 | 1.638 | 1.480 | 0.470 | 0.744 | 0.624 | 8.071 | failure |
| 80 | `lat_stitch_mean_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.547 | 0.481 | 0.887 | 0.587 | 0.351 | 0.719 | 0.275 | failure |
| 80 | `lat_stitch_mean_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.547 | 0.481 | 0.887 | 0.586 | 0.351 | 0.719 | 0.275 | failure |
| 80 | `lat_stitch_slerp_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.553 | 0.624 | 0.487 | 0.437 | 0.316 | 0.580 | 0.322 | failure |
| 80 | `lat_stitch_slerp_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.553 | 0.624 | 0.487 | 0.436 | 0.316 | 0.580 | 0.322 | failure |
| 80 | `lat_sum_z0enc_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.614 | 1.819 | 1.589 | 0.579 | 0.935 | 0.650 | 6.485 | failure |
| 80 | `lat_sum_z0enc_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.612 | 1.819 | 1.589 | 0.571 | 0.935 | 0.650 | 6.485 | failure |
| 80 | `lat_stitch_z0enc_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.511 | 1.663 | 1.630 | 0.475 | 0.928 | 0.659 | 6.362 | failure |
| 80 | `lat_stitch_z0enc_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.511 | 1.663 | 1.630 | 0.475 | 0.928 | 0.659 | 6.362 | failure |
| 80 | `lat_stitch_mean_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.517 | 0.440 | 0.884 | 0.552 | 0.668 | 0.688 | 0.278 | failure |
| 80 | `lat_stitch_mean_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.517 | 0.440 | 0.884 | 0.551 | 0.668 | 0.688 | 0.278 | failure |
| 80 | `lat_stitch_slerp_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.557 | 0.630 | 0.478 | 0.446 | 0.292 | 0.597 | 0.259 | failure |
| 80 | `lat_stitch_slerp_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.556 | 0.630 | 0.478 | 0.445 | 0.292 | 0.597 | 0.259 | failure |

Width 80: the re-refined latents decode to the main run's `rt_A_r100` / `rt_B_r100` within 0.018 / 0.0035 (largest absolute difference of a weight).

| 96 | `lat_sum_z0enc_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.468 | 1.115 | 1.399 | 0.408 | 1.163 | 0.668 | 10.171 | failure |
| 96 | `lat_sum_z0enc_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.466 | 1.115 | 1.399 | 0.402 | 1.163 | 0.668 | 10.171 | failure |
| 96 | `lat_stitch_z0enc_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.408 | 1.002 | 1.414 | 0.376 | 1.039 | 0.673 | 10.221 | failure |
| 96 | `lat_stitch_z0enc_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.408 | 1.002 | 1.414 | 0.374 | 1.039 | 0.673 | 10.221 | failure |
| 96 | `lat_stitch_mean_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.450 | 0.322 | 0.942 | 0.429 | 0.346 | 0.744 | 0.356 | failure |
| 96 | `lat_stitch_mean_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.450 | 0.322 | 0.942 | 0.427 | 0.346 | 0.744 | 0.356 | failure |
| 96 | `lat_stitch_slerp_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.404 | 0.340 | 0.646 | 0.322 | 0.287 | 0.623 | 0.339 | failure |
| 96 | `lat_stitch_slerp_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.404 | 0.340 | 0.646 | 0.320 | 0.287 | 0.623 | 0.339 | failure |
| 96 | `lat_sum_z0enc_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.405 | 1.406 | 1.568 | 0.580 | 1.288 | 0.721 | 6.119 | failure |
| 96 | `lat_sum_z0enc_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.399 | 1.406 | 1.568 | 0.550 | 1.288 | 0.721 | 6.119 | failure |
| 96 | `lat_stitch_z0enc_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.070 | 0.954 | 1.548 | 0.352 | 1.142 | 0.674 | 5.260 | failure |
| 96 | `lat_stitch_z0enc_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.069 | 0.954 | 1.548 | 0.350 | 1.142 | 0.674 | 5.260 | failure |
| 96 | `lat_stitch_mean_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.447 | 0.325 | 0.933 | 0.404 | 0.768 | 0.735 | 0.327 | failure |
| 96 | `lat_stitch_mean_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.447 | 0.325 | 0.933 | 0.402 | 0.768 | 0.735 | 0.327 | failure |
| 96 | `lat_stitch_slerp_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.410 | 0.357 | 0.599 | 0.314 | 0.263 | 0.641 | 0.269 | failure |
| 96 | `lat_stitch_slerp_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.409 | 0.357 | 0.599 | 0.312 | 0.263 | 0.641 | 0.269 | failure |

Width 96: the re-refined latents decode to the main run's `rt_A_r100` / `rt_B_r100` within 1.5e-05 / 2.3e-05 (largest absolute difference of a weight).

| 112 | `lat_sum_z0enc_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.096 | 0.426 | 1.462 | 0.251 | 0.938 | 0.748 | 9.729 | failure |
| 112 | `lat_sum_z0enc_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.094 | 0.426 | 1.462 | 0.242 | 0.938 | 0.748 | 9.729 | failure |
| 112 | `lat_stitch_z0enc_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.020 | 0.357 | 1.477 | 0.211 | 0.793 | 0.745 | 9.211 | failure |
| 112 | `lat_stitch_z0enc_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.019 | 0.357 | 1.477 | 0.207 | 0.793 | 0.745 | 9.211 | failure |
| 112 | `lat_stitch_mean_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.397 | 0.219 | 0.603 | 0.257 | 0.417 | 0.906 | 0.360 | failure |
| 112 | `lat_stitch_mean_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.397 | 0.219 | 0.603 | 0.254 | 0.417 | 0.906 | 0.360 | failure |
| 112 | `lat_stitch_slerp_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.317 | 0.192 | 0.630 | 0.188 | 0.388 | 0.666 | 0.349 | failure |
| 112 | `lat_stitch_slerp_masked_r0` | 0 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.317 | 0.192 | 0.630 | 0.184 | 0.388 | 0.666 | 0.349 | failure |
| 112 | `lat_sum_z0enc_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.090 | 0.701 | 1.221 | 0.540 | 0.833 | 0.711 | 6.930 | failure |
| 112 | `lat_sum_z0enc_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 1.073 | 0.701 | 1.221 | 0.449 | 0.833 | 0.711 | 6.930 | failure |
| 112 | `lat_stitch_z0enc_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.733 | 0.314 | 1.135 | 0.167 | 0.826 | 0.742 | 5.387 | failure |
| 112 | `lat_stitch_z0enc_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.733 | 0.314 | 1.135 | 0.164 | 0.826 | 0.742 | 5.387 | failure |
| 112 | `lat_stitch_mean_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.332 | 0.166 | 0.626 | 0.189 | 0.423 | 0.789 | 0.353 | failure |
| 112 | `lat_stitch_mean_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.332 | 0.166 | 0.626 | 0.187 | 0.423 | 0.789 | 0.353 | failure |
| 112 | `lat_stitch_slerp_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.295 | 0.164 | 0.627 | 0.148 | 0.381 | 0.675 | 0.301 | failure |
| 112 | `lat_stitch_slerp_masked_r100` | 100 | 0.0 | 0.0 | 100.0 | n/a/n/a | 0.295 | 0.164 | 0.627 | 0.146 | 0.381 | 0.675 | 0.301 | failure |

Width 112: the re-refined latents decode to the main run's `rt_A_r100` / `rt_B_r100` within 0.014 / 4.8e-06 (largest absolute difference of a weight).

