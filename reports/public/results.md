# Criteo v2.1 sample

Sample of 500,000 people with 128 control and 1,301 treatment conversions.

## Conversions (primary)

Holdout of 200,000 people. Each list gets 40,000 contacts.

| Policy | Estimated extra outcomes | Approximate 95% interval |
| --- | ---: | ---: |
| Random | 45 | -3 to 92 |
| Response | 311 | 217 to 404 |
| Uplift | 230 | 145 to 314 |
| Uplift minus response | -81 | -121 to -41 |

Keep response targeting at this budget.

| Rule | AUUC per 1,000 [95% interval] | Qini area per 1,000 [95% interval] |
| --- | ---: | ---: |
| Random | 0.780 [0.499, 1.030] | -0.001 [-0.154, 0.142] |
| Response | 1.540 [1.076, 1.982] | 0.758 [0.528, 0.984] |
| Uplift | 1.139 [0.705, 1.562] | 0.357 [0.119, 0.603] |

## Visits (secondary)

Holdout of 200,000 people. Each list gets 40,000 contacts.

| Policy | Estimated extra outcomes | Approximate 95% interval |
| --- | ---: | ---: |
| Random | 445 | 223 to 668 |
| Response | 2,311 | 1,850 to 2,772 |
| Uplift | 1,937 | 1,545 to 2,329 |
| Uplift minus response | -374 | -637 to -112 |

This secondary outcome cannot override the conversion decision.

| Rule | AUUC per 1,000 [95% interval] | Qini area per 1,000 [95% interval] |
| --- | ---: | ---: |
| Random | 6.544 [5.146, 7.811] | 0.218 [-0.533, 0.885] |
| Response | 11.720 [9.529, 13.695] | 5.394 [4.339, 6.335] |
| Uplift | 9.669 [7.629, 11.372] | 3.343 [2.277, 4.415] |

![Budget comparison and gains](chart.png)

The fixed-budget comparison uses paired holdout contributions. AUUC integrates cumulative inverse-weighted gain over the fraction contacted. Qini area subtracts the straight line from zero to total gain. Random uses a fixed random ordering.

Area intervals use 500 holdout row bootstraps. The estimator treats the fitted rankings and assignment probability as fixed. The intervals exclude model training variation.

## Source

Diemert et al., A Large Scale Benchmark for Uplift Modeling, AdKDD 2018. [Criteo v2.1](https://huggingface.co/datasets/criteo/criteo-uplift) uniform sample of 500,000 rows. This example report uses [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The publisher sampled the data. Do not project the magnitude onto a real campaign.

Archive SHA-256 `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`
