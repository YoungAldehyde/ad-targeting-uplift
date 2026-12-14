"""Compare fixed-budget contact lists using randomized holdout outcomes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split


def trial(n=60000, seed=19):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n,6))
    t = rng.binomial(1,.6,n)
    # Frequent shoppers convert without an offer. Price-sensitive shoppers may switch.
    base = expit(-2.8+1.5*x[:,0])
    lift = .18*(x[:,1]>.5)*(x[:,0]<.3)*(1-base)
    return x,t,rng.binomial(1,base+t*lift)


def load(path):
    # Independent priorities give every row the same chance, regardless of file order.
    rng = np.random.default_rng(924)
    kept = None
    for chunk in pd.read_csv(path,chunksize=250000):
        chunk['_priority'] = rng.random(len(chunk))
        kept = pd.concat([kept,chunk],ignore_index=True).nsmallest(500000,'_priority')
    if kept is None or kept.empty:
        raise ValueError('Empty trial')
    d = kept.reset_index(drop=True)
    x = d[[f'f{i}' for i in range(12)]].to_numpy()
    t = d.treatment.to_numpy()
    y = d.conversion.to_numpy()
    if not np.isin(t,[0,1]).all() or not np.isin(y,[0,1]).all():
        raise ValueError('Expected binary treatment and conversion')
    return x,t.astype(int),y.astype(int)


def pick(score, budget):
    if not 0<budget<=len(score) or not np.isfinite(score).all():
        raise ValueError('Invalid budget or scores')
    chosen = np.zeros(len(score),dtype=bool)
    chosen[np.argsort(-np.asarray(score),kind='stable')[:budget]] = True
    return chosen


def pseudo_outcome(t,y,e):
    if not 0<e<1 or not np.isin(t,[0,1]).all() or not np.isin(y,[0,1]).all():
        raise ValueError('A binary randomized trial with two arms is required')
    return y*(t/e-(1-t)/(1-e))


def interval(z):
    """Approximate total and interval conditional on the trained policy."""
    half = 1.96*z.std(ddof=1)*np.sqrt(len(z))
    return z.sum(),z.sum()-half,z.sum()+half


def compare(x,t,y):
    train,test = train_test_split(np.arange(len(t)),test_size=.4,random_state=7)
    pred = []
    for arm in (0,1):
        idx = train[t[train]==arm]
        if len(np.unique(y[idx]))!=2:
            raise ValueError('Each training arm needs both outcomes')
        model = HistGradientBoostingClassifier(max_leaf_nodes=9,max_iter=75,min_samples_leaf=90,
                                               random_state=19)
        pred.append(model.fit(x[idx],y[idx]).predict_proba(x[test])[:,1])
    budget = len(test)//5
    scores = {'Random':np.random.default_rng(41).random(len(test)),
              'Response':pred[1],'Uplift':pred[1]-pred[0]}
    masks = {name:pick(score,budget) for name,score in scores.items()}
    z = pseudo_outcome(t[test],y[test],t[train].mean())
    totals = {name:interval(mask*z) for name,mask in masks.items()}
    totals['Uplift minus response'] = interval((masks['Uplift'].astype(int)-masks['Response'])*z)
    return len(test),budget,totals


def main():
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser()
    parser.add_argument('--criteo')
    path = parser.parse_args().criteo
    x,t,y = load(path) if path else trial()
    n,budget,rows = compare(x,t,y)
    out = Path('reports')
    out.mkdir(exist_ok=True)
    label = 'Criteo v2.1 sample' if path else 'Synthetic campaign'
    lines = ['# '+label,'',f'Trial of {len(y):,} people with {y[t==0].sum():,} control and {y[t==1].sum():,} treatment conversions.', '',f'Holdout of {n:,} people. Each list gets {budget:,} contacts.','',
             '| Policy | Estimated extra conversions | Approximate 95% interval |',
             '| --- | ---: | ---: |']
    for name,(estimate,lo,hi) in rows.items():
        lines.append(f'| {name} | {estimate:,.0f} | {lo:,.0f} to {hi:,.0f} |')
    lines += ['','Test uplift online.' if rows['Uplift minus response'][1]>0 else
              'Hold the change. The lower bound does not establish an uplift advantage.',
              '','![Policy estimates and uncertainty](chart.png)','',
              'The interval treats the fitted models and estimated assignment rate as fixed. It does not include training variation.']
    fig,ax = plt.subplots(figsize=(8,3.4))
    for name,(mid,lo,hi) in list(rows.items())[:3]:
        ax.errorbar(mid,name,xerr=hi-mid,fmt='o',capsize=5,color='#006658')
    ax.set_xlabel('Estimated incremental conversions at the same budget')
    ax.margins(y=.32)
    ax.axvline(0,color='grey',linewidth=.8)
    fig.tight_layout()
    fig.savefig(out/'chart.png')
    (out/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
