"""Data loading, model training and evaluation for the dashboard."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
THRESHOLDS = np.round(np.linspace(0, 1, 101), 2)
MAX_ROC_POINTS = 300


def load_dataset(csv_path=None, target=None, name=None):
    """Return (X, y, info). The minority class is always the positive class (y == 1)."""
    if csv_path is None:
        raw = load_breast_cancer(as_frame=True)
        X, y = raw.data, (raw.target == 0).astype(int)  # sklearn codes malignant as 0
        info = dict(
            name="Breast Cancer Wisconsin (Diagnostic)",
            positive_label="Malignant", negative_label="Benign",
            rationale=("Real clinical data (cell-nucleus measurements from biopsies) with a natural "
                       "37% / 63% class split. A missed malignant case is far costlier than a false "
                       "alarm, so accuracy alone is misleading and the threshold trade-off matters."))
    else:
        df = pd.read_csv(csv_path)
        y_raw = df.pop(target)
        minority = y_raw.value_counts().idxmin()
        y = (y_raw == minority).astype(int)
        X = df.select_dtypes("number").fillna(df.median(numeric_only=True))
        info = dict(name=name or csv_path, positive_label=f"{target}={minority}",
                    negative_label="other", rationale="User-supplied dataset; minority class is positive.")
    info.update(n_samples=len(y), n_features=X.shape[1], n_positive=int(y.sum()),
                n_negative=int((1 - y).sum()), positive_rate=float(y.mean()))
    return X, y.to_numpy(), info


def build_models():
    """Every model handles imbalance through class weights."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", min_samples_leaf=2,
            n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=200, learning_rate=0.05, random_state=SEED),
    }


def confusion_by_threshold(y_true, scores):
    """tp/fp/fn/tn counts at every threshold in THRESHOLDS (vectorised)."""
    predicted = scores[None, :] >= THRESHOLDS[:, None]
    actual = y_true.astype(bool)[None, :]
    tp = (predicted & actual).sum(1)
    fp = (predicted & ~actual).sum(1)
    fn = (~predicted & actual).sum(1)
    tn = (~predicted & ~actual).sum(1)
    return {k: v.tolist() for k, v in dict(tp=tp, fp=fp, fn=fn, tn=tn).items()}


def downsample_roc(fpr, tpr):
    keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), MAX_ROC_POINTS)).astype(int))
    return {"fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist()}


def run(csv_path=None, target=None, name=None, test_size=0.3):
    X, y, info = load_dataset(csv_path, target, name)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
    info.update(test_size=len(y_te), test_positive=int(y_te.sum()))
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    results = []
    for model_name, model in build_models().items():
        cv_scores = cross_validate(model, X_tr, y_tr, cv=cv, scoring=["roc_auc", "f1"], n_jobs=1)
        model.fit(X_tr, y_tr)
        scores = model.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, scores)
        results.append(dict(
            name=model_name,
            roc_auc=roc_auc_score(y_te, scores),
            pr_auc=average_precision_score(y_te, scores),
            cv_roc_auc=[cv_scores["test_roc_auc"].mean(), cv_scores["test_roc_auc"].std()],
            cv_f1=[cv_scores["test_f1"].mean(), cv_scores["test_f1"].std()],
            roc=downsample_roc(fpr, tpr),
            counts=confusion_by_threshold(y_te, scores)))
    return dict(dataset=info, thresholds=THRESHOLDS.tolist(), models=results)
