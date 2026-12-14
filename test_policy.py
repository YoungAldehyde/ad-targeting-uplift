import numpy as np
import pytest
from run import pick,pseudo_outcome,trial,interval,compare


def test_budget_and_ties():
    assert pick([2,3,3,1],1).tolist()==[False,True,False,False]
    with pytest.raises(ValueError):
        pick([1],2)


def test_incremental_conversions():
    z = pseudo_outcome(np.array([1,0,1,0]),np.array([1,1,1,0]),.5)
    assert z.sum()==2
    assert interval(z-z)==(0,0,0)


def test_holdout():
    n,k,rows = compare(*trial(3000))
    assert n==1200 and k==240
    assert rows['Uplift minus response'][0]==pytest.approx(rows['Uplift'][0]-rows['Response'][0])
