# Criteo v2.1 sample

Trial of 500,000 people with 128 control and 1,301 treatment conversions.

Holdout of 200,000 people. Each list gets 40,000 contacts.

| Policy | Estimated extra conversions | Approximate 95% interval |
| --- | ---: | ---: |
| Random | 45 | -3 to 92 |
| Response | 311 | 217 to 404 |
| Uplift | 230 | 145 to 314 |
| Uplift minus response | -81 | -121 to -41 |

Hold the change. The lower bound does not establish an uplift advantage.

![Policy estimates and uncertainty](chart.png)

The interval treats the fitted models and estimated assignment rate as fixed. It does not include training variation.

## Source

Diemert et al., A Large Scale Benchmark for Uplift Modeling, AdKDD 2018. [Criteo v2.1](https://huggingface.co/datasets/criteo/criteo-uplift) uniform sample of 500,000 rows. This example report uses [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The publisher sampled the data. Do not project the magnitude onto a real campaign.

Archive SHA-256 `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`
