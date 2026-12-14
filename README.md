# Who buys because of the ad?

A marketing team can reach only **20% of eligible shoppers**. One model ranks people by their likelihood of buying after an ad. Another estimates how much the ad changes each person's likelihood of buying. This project compares both lists under an equal contact budget.

For example, a shopper with 80% purchase probability without the ad and 81% with it is a strong buyer. A shopper who moves from 5% to 12% has more room for the campaign to change the outcome.

**Public data decision — keep the response baseline.** In the [Criteo sample](reports/public/results.md), both policies had a budget of 40,000 contacts. The uplift list produced an estimated 81 fewer incremental purchases than the response list. The paired interval ran from 121 fewer to 41 fewer. I would check calibration and the small number of control conversions before proposing another test. This is an offline estimate on sampled data.

**Why the simulation gives a different answer.** At 4,800 contacts each, the synthetic holdout suggests roughly 847 more incremental purchases for uplift than response targeting. The paired 95% interval runs from 674 to 1,020. The generator deliberately includes a group that benefits from an offer.

![Incremental purchases at equal budget](reports/chart.png)

**[Public results](reports/public/results.md)** · [Synthetic results](reports/results.md) · [Read the decision rule](docs/test.md)

## What the code measures

- Train two response models on disjoint randomized arms. Score the holdout once with the treated model and once with the treated minus control prediction.
- Use the original randomized assignments to estimate incremental conversions for each list. Compare the two policies on the same shoppers. The difference interval accounts for overlap.
- Fix the budget before looking at outcomes. Include a random targeting benchmark and report uncertainty. High observed conversion among selected users alone cannot establish lift.

The default synthetic trial has both habitual buyers and customers who respond to an offer. It deliberately gives the policies different incentives. Results are a worked example.

## Reproduce the public benchmark

Download the [Criteo Uplift Prediction Dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) v2.1 separately and run `python run.py --criteo data/criteo-uplift-v2.1.csv.gz`. The first attempt used a 250,000-row prefix. It lacked both outcomes in at least one training arm. The current loader assigns random priorities across the entire file in chunks and keeps up to 500,000 observations before splitting. Run `python public_sample.py` to reproduce the full download and aggregate report. The features are f0 through f11. Exposure is post-assignment and excluded.

Diemert et al., *A Large Scale Benchmark for Uplift Modeling*, AdKDD 2018. [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Respect the provider's terms. No source records are included. Sampling in the public release changes the population and the original lift. Treat its results as a comparison within the sample. The simple estimator assumes a common assignment probability.

## Run it

Use Python 3.11 in a fresh virtual environment. The default run uses seeded synthetic data and needs no account.

```sh
python -m pip install -r requirements.txt
python run.py
python -m pytest -q
```

Open [the generated report](reports/results.md) or see the [latest verification run](https://github.com/YoungAldehyde/ad-targeting-uplift/actions).

## 한국어 요약

동일한 예산으로 구매 가능성이 높은 고객과 광고 덕분에 구매할 고객을 비교합니다. 무작위 실험의 별도 평가 표본에서 추가 전환 수와 불확실성을 함께 추정합니다. Criteo 표본에서는 업리프트 방식의 추정 추가 구매가 기존 방식보다 81건 적어 전환을 보류했습니다.
