"""Deterministic donor-balanced training allocations shared by the two classifier families."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import sparse
from blood import cohort, DS, TYPES
from core import row_sum, raw_ladder
from paths import DATA

@dataclass
class TrainingFold:
    held: str
    n: int
    depth: int
    counts: sparse.csr_matrix
    labels: np.ndarray
    truth: np.ndarray
    donor_counts: tuple
    eligibility: int
    cap: float = np.nan
    cost: float = np.nan

def reference_folds(rep,cell_counts,budgets=None):
    m,x,y=cohort()
    donors=m.donor.to_numpy();groups=np.unique(donors)
    rng=np.random.default_rng([67081,2,rep])
    chosen=np.stack([rng.choice(np.flatnonzero(donors==h),400,replace=False) for h in groups])
    pos=np.arange(chosen.size).reshape(chosen.shape)
    ladder=raw_ladder(x,m.umi.to_numpy(),chosen.ravel(),DS,3,rep,seed=67081)
    for h,held in enumerate(groups):
        order=rng.permutation(np.delete(np.arange(len(groups)),h))
        sequence=pos[order].T.ravel()
        truth=y[donors==held]
        for n in cell_counts:
            ix=sequence[:n];ids=chosen.ravel()[ix]
            assert len(np.unique(ids))==n and not np.any(donors[ids]==held)
            per=tuple(int((donors[ids]==g).sum()) for g in groups)
            for d in DS:
                if budgets is not None and n*d not in budgets:continue
                z=ladder[d][ix]
                assert row_sum(z).sum()==n*d
                yield TrainingFold(held,n,d,z,y[ids],truth,per,2048)

def priced_folds(rep,cases_by_pool):
    m=pd.read_csv(DATA/"high_t_cells.csv")
    x=sparse.load_npz(DATA/"high_t_counts.npz")
    assert np.array_equal(row_sum(x),m.nCount_RNA)
    y=pd.Categorical(m["celltype.l2"],categories=TYPES).codes.astype(np.int64)
    original,_,yq=cohort();donors=m.donor.to_numpy();groups=np.unique(donors)
    rng=np.random.default_rng([482709,rep]);ranks=rng.random(len(m))
    orders={h:rng.permutation(np.delete(groups,i)) for i,h in enumerate(groups)}
    for pool,cases in cases_by_pool.items():
        depths=sorted({case[1] for case in cases})
        candidates=np.flatnonzero(m[f"pool_{pool}"].to_numpy())
        per_donor={}
        for h in groups:
            ix=np.flatnonzero(donors[candidates]==h)
            per_donor[h]=ix[np.argsort(ranks[candidates[ix]])]
        ladder=raw_ladder(x,m.nCount_RNA.to_numpy(),candidates,depths,pool,rep,seed=482709)
        for held in groups:
            lists=[per_donor[h] for h in orders[held]]
            sequence=np.array([a[i] for i in range(max(map(len,lists))) for a in lists if i<len(a)])
            truth=yq[original.donor.eq(held)]
            for n,d,cap,cost in cases:
                ix=sequence[:n];ids=candidates[ix];z=ladder[d][ix]
                assert len(np.unique(ids))==n and not np.any(donors[ids]==held) and row_sum(z).sum()==n*d
                per=tuple(int((donors[ids]==g).sum()) for g in groups)
                yield TrainingFold(held,n,d,z,y[ids],truth,per,pool,cap,cost)
