# Who buys because of an ad?

**Keep the response model at the current budget.** In the Criteo sample, the uplift list yielded an estimated **81 fewer incremental purchases** than the response list. The paired 95% interval ran from 121 fewer to 41 fewer.

Each method could contact 40,000 of the same 200,000 held-out shoppers. Response ranks people by how likely they are to buy after seeing an offer. Uplift ranks them by how much the offer is expected to change that likelihood.

![Criteo. Conversions and visits at a 20% contact budget and cumulative Qini curves](reports/public/chart.png)

[Public results and intervals](reports/public/results.md) · [Decision rule and online experiment](docs/test.md)

## What the comparison tells us

| Outcome | Response list | Uplift list | Estimated difference, uplift minus response |
| --- | ---: | ---: | ---: |
| Additional purchases, primary | 311 | 230 | -81 |
| Additional visits, secondary | 2,311 | 1,937 | -374 |

The model estimates a response for each randomized arm. For each list, the evaluation weights purchases by the inverse assignment probability and subtracts the control contribution. Comparing the lists on the same shoppers cancels shared selections. The estimated purchase difference determines the decision. Visits provide a separate check.

The loader samples 500,000 rows across the full file. Only 128 control conversions appear in that sample, so the untreated prediction has little evidence for rare outcomes. The intervals condition on fixed rankings. A useful follow-up would check stability across training samples. The report also gives AUUC and Qini areas with 500 holdout bootstraps.

## Why the synthetic result goes the other way

The [synthetic generator](reports/results.md) includes people who respond strongly to the offer. Under that assumption uplift wins by an estimated 847 purchases at 4,800 contacts per list. This example checks that the method can detect a benefit when one is built in.

![Synthetic data, estimated extra purchases and Qini curve](reports/chart.png)

## Data and credit

Diemert et al., *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018. [Criteo v2.1](https://ailab.criteo.com/criteo-uplift-prediction-dataset/), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The public release was sampled, so the comparison applies to this sample. The estimator assumes a common assignment probability and excludes post-assignment exposure.

## Reproduce it

Use Python 3.11 in a fresh environment. Run the first three commands for the synthetic example and tests. The last command downloads the public dataset into temporary storage and writes aggregate results to `reports/public/`. No source rows are committed.

```sh
python -m pip install -r requirements.txt
python run.py
python -m pytest -q
python public_sample.py
```

[See the verification runs](https://github.com/YoungAldehyde/ad-targeting-uplift/actions)

## 한국어 요약

같은 4만 명에게 광고할 수 있을 때 어떤 고객을 고를지 비교했습니다. Criteo 표본에서 업리프트 방식의 추정 추가 구매가 기존 반응 모델보다 81건 적어 기존 방식을 유지하는 결론입니다.
