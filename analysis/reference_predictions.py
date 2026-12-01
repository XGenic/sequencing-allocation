"""The two archived classifier rules used in the reference-design follow-ups."""
import numpy as np
from scipy.spatial.distance import cdist

from classifier_robustness import K, vote
from core import classifier, features_for


def predict_pair(train_counts, train_labels, queries):
    """Fit once; yield (query depth, rule, predictions) for sqrt-CP10k query matrices."""
    train, genes, _, _ = features_for(train_counts, 'sqrt')
    pca, logistic, whitened = classifier(train, train_labels)
    del train
    scale = np.sqrt(pca.explained_variance_)
    ordinary = whitened * scale
    for depth, query in queries.items():
        test = pca.transform(query[:, genes].toarray().astype(np.float64))
        yield depth, 'logistic', logistic.predict(test)
        # The original stable distance sort, inverse-distance votes, and exact-match rule.
        # Batching controls peak distance/sort memory even for 3,200 training cells.
        test *= scale
        pred = np.empty(len(test), dtype=train_labels.dtype)
        for start in range(0, len(test), 128):
            block = slice(start, start + 128)
            pred[block] = vote(cdist(test[block], ordinary, 'euclidean'), train_labels, K)
        yield depth, 'knn_unwhitened', pred
