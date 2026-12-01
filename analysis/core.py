"""Shared count thinning and donor-held-out classifiers."""
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parents[1]
PANCREAS_DATA = HERE / "data/pancreas"
SCRATCH = HERE / ".cache/allocation"
OUT = HERE / "results/allocation"
SEED = 20261127
PAN_TYPES = ("acinar", "alpha", "beta", "delta", "ductal", "gamma")
DEPTHS = (16,32,64,128,256,512,1024,2048,4096,8192,12500)
MASK = ("INS","GCG","SST","PPY","PRSS1","REG1A","TTR","PRSS2","CPA1","IAPP")


def raw_ladder(matrix, totals, cells, depths, stream, repeat, seed=SEED):
    """Integer samples without replacement. A residual category spends unused reads."""
    n_genes = matrix.shape[1]
    levels = sorted(set(depths), reverse=True)
    data = {d:[] for d in levels}
    cols = {d:[] for d in levels}
    pointers = {d:[0] for d in levels}
    for cell in cells:
        start,end = matrix.indptr[cell:cell+2]
        counts = matrix.data[start:end].astype(np.int64)
        residual = int(totals[cell]) - counts.sum()
        assert residual >= 0 and levels[0] <= totals[cell]
        colors = np.append(counts,residual)
        indices = np.append(matrix.indices[start:end],np.int32(n_genes))
        rng = np.random.default_rng([seed,stream,repeat,int(cell)])
        for d in levels:
            draw = rng.multivariate_hypergeometric(colors,int(d))
            assert draw.sum() == d
            nz = draw > 0
            colors,indices = draw[nz],indices[nz]
            stop = len(indices)-int(indices[-1] == n_genes)
            data[d].append(colors[:stop].astype(np.int32))
            cols[d].append(indices[:stop])
            pointers[d].append(pointers[d][-1]+stop)
    return {d:sparse.csr_matrix((np.concatenate(data[d]),np.concatenate(cols[d]),pointers[d]),
                                shape=(len(cells),n_genes)) for d in levels}


def row_sum(matrix):
    return np.asarray(matrix.sum(axis=1)).ravel()


def transform(matrix, totals, mode, scale, l2_denominator=None):
    out = matrix.astype(np.float32)
    multiplier = (scale/np.maximum(totals,1)).astype(np.float32)
    out.data *= np.repeat(multiplier,np.diff(out.indptr))
    if mode == "sqrt":
        np.sqrt(out.data,out=out.data)
    else:
        np.log1p(out.data,out=out.data)
    if mode == "log_l2":
        if l2_denominator is None:
            l2_denominator=np.sqrt(row_sum(out.power(2)))
        out.data /= np.repeat(np.maximum(l2_denominator,1e-12),np.diff(out.indptr))
    return out


def residuals(matrix, totals, rates, cap):
    mu = totals[:,None] * rates
    sigma = np.sqrt(mu + mu**2/100.0)
    value = matrix.toarray().astype(np.float64)-mu
    np.divide(value,sigma,out=value,where=sigma>0)
    return np.clip(value,-cap,cap)


def features_for(train, mode):
    totals = row_sum(train)
    scale = {"log100":100.0,"adaptive":float(np.median(totals[totals>0]))}.get(mode,10000.0)
    cap=np.sqrt(train.shape[0])
    rates=None
    if mode == "pearson":
        rates=np.asarray(train.sum(axis=0)).ravel().astype(np.float64)/totals.sum()
        active=np.flatnonzero(rates)
        var=np.zeros(len(rates))
        for idx in np.array_split(active,max(1,(len(active)+511)//512)):
            var[idx]=residuals(train[:,idx],totals,rates[idx],cap).var(axis=0)
    else:
        norm=transform(train,totals,mode,scale)
        sums=np.asarray(norm.sum(axis=0,dtype=np.float64)).ravel()
        sq=np.asarray(norm.power(2).sum(axis=0,dtype=np.float64)).ravel()
        var=np.maximum(0,sq/train.shape[0]-(sums/train.shape[0])**2)
    n=min(1000,np.count_nonzero(var))
    features=np.sort(np.argsort(-var,kind="stable")[:n])
    if mode=="pearson":
        xt=residuals(train[:,features],totals,rates[features],cap)
    else:
        xt=norm[:,features].toarray().astype(np.float64)
    return xt,features,dict(mode=mode,scale=scale,cap=cap,rates=None if rates is None else rates[features]),float(np.median(var[features]))


class Query:
    def __init__(self, matrix):
        self.matrix=matrix
        self.total=row_sum(matrix)
        self.l2=None

    def project_features(self, features, fitted):
        mode,scale=fitted["mode"],fitted["scale"]
        if mode=="pearson":
            return residuals(self.matrix[:,features],self.total,fitted["rates"],fitted["cap"])
        if mode=="log_l2" and self.l2 is None:
            self.l2=np.sqrt(row_sum(transform(self.matrix,self.total,"log",scale).power(2)))
        return transform(self.matrix[:,features],self.total,mode,scale,self.l2).toarray().astype(np.float64)


def classifier(xt,y,use_pca=True):
    pca=None
    if use_pca:
        pca=PCA(n_components=min(20,len(y)-1,xt.shape[1]),whiten=True,
                svd_solver="randomized",iterated_power=5,random_state=2301).fit(xt)
        xt=pca.transform(xt)
    lr=LogisticRegression(class_weight="balanced", C=100/len(y), solver="lbfgs",max_iter=1000,tol=1e-6)
    lr.fit(xt,y)
    assert lr.n_iter_.max()<1000
    return pca,lr,xt


def scores(y,pred,k):
    cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
    support=cm.sum(1)
    assert support.min()>0 and cm.sum()==len(y)
    f1=2*cm.diagonal()/(support+cm.sum(0))
    return float(f1.mean()),float((cm.diagonal()/support).mean()),cm
