# Synthetic campaign

Trial of 60,000 people with 2,739 control and 5,227 treatment conversions.

Holdout of 24,000 people. Each list gets 4,800 contacts.

| Policy | Estimated extra conversions | Approximate 95% interval |
| --- | ---: | ---: |
| Random | 116 | 16 to 215 |
| Response | -52 | -215 to 111 |
| Uplift | 796 | 700 to 891 |
| Uplift minus response | 847 | 674 to 1,020 |

Test uplift online.

![Policy estimates and uncertainty](chart.png)

The interval treats the fitted models and estimated assignment rate as fixed. It does not include training variation.
