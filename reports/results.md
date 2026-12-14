# Synthetic data

Sample of 60,000 people with 2,739 control and 5,227 treatment conversions.

## Conversions (primary)

Holdout of 24,000 people. Each list gets 4,800 contacts.

| Policy | Estimated extra outcomes | Approximate 95% interval |
| --- | ---: | ---: |
| Random | 116 | 16 to 215 |
| Response | -52 | -215 to 111 |
| Uplift | 796 | 700 to 891 |
| Uplift minus response | 847 | 674 to 1,020 |

Propose an online test.

| Rule | AUUC per 1,000 [95% interval] | Qini area per 1,000 [95% interval] |
| --- | ---: | ---: |
| Random | 11.386 [5.550, 16.448] | -0.141 [-2.854, 2.405] |
| Response | 16.458 [9.079, 23.807] | 4.931 [1.915, 7.969] |
| Uplift | 26.770 [21.675, 31.770] | 15.244 [12.537, 18.485] |

![Budget comparison and gains](chart.png)

The fixed-budget comparison uses paired holdout contributions. AUUC integrates cumulative inverse-weighted gain over the fraction contacted. Qini area subtracts the straight line from zero to total gain. Random uses a fixed random ordering.

Area intervals use 500 holdout row bootstraps. The estimator treats the fitted rankings and assignment probability as fixed. The intervals exclude model training variation.
