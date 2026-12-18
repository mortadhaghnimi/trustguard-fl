"""Fixed decision rule. No test-driven threshold selection."""

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score


def metrics(y, p, cat):
    pred = p >= 0.5
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        accuracy=(tp + tn) / len(y),
        precision=tp / max(tp + fp, 1),
        recall=tp / (tp + fn),
        macro_f1=tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn),
        auc=roc_auc_score(y, p),
        fpr=fp / (fp + tn),
        **{"recall_" + k: float(pred[cat == k].mean()) for k in np.unique(cat[y == 1])},
    )
