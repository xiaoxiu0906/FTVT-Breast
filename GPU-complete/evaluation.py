"""Metrics from saved predictions and patient-aligned paired inference."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_auc_score

from data import LABELS
from models import CV


def calculate(frame):
    matrix = confusion_matrix(frame.label, frame.prediction, labels=range(4))
    tp = matrix.diagonal()
    fp, fn = matrix.sum(0) - tp, matrix.sum(1) - tp
    tn = matrix.sum() - tp - fp - fn
    def divide(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    f1 = divide(2 * tp, 2 * tp + fp + fn)
    specificity = divide(tn, tn + fp)
    overall = dict(n=int(matrix.sum()), accuracy=tp.sum() / matrix.sum(),
                   macro_precision=precision.mean(), macro_recall=recall.mean(),
                   macro_f1=f1.mean(), macro_specificity=specificity.mean())
    probs = [f"p{i}" for i in range(4)]
    if frame.label.nunique() == 4 and set(probs) <= set(frame):
        overall["macro_auc_ovr"] = roc_auc_score(frame.label, frame[probs], multi_class="ovr")
    per_class = pd.DataFrame(dict(subtype=LABELS, n=tp + fn, precision=precision, recall=recall,
                                  f1=f1, specificity=specificity, false_negatives=fn,
                                  ovr_accuracy=(tp + tn) / matrix.sum()))
    return overall, per_class, matrix


def pairwise(oof, expected, comparators):
    join_columns = ["patient_id", "sample_id", "fold", "label", "image_sha256"]
    expected = expected.set_index("patient_id").sort_index()

    def model_predictions(model):
        rows = oof.loc[oof.model.eq(model)].set_index("patient_id", verify_integrity=True).sort_index()
        if not rows.index.equals(expected.index):
            raise ValueError(f"{model}: missing or extra out-of-fold patients")
        for key in join_columns[1:]:
            if not np.array_equal(rows[key].to_numpy(), expected[key].to_numpy()):
                raise ValueError(f"{model}: out-of-fold {key} mismatch")
        return rows.prediction.to_numpy() == rows.label.to_numpy()

    reference = model_predictions("vit_l_16")
    rows = []
    for model in comparators:
        other = model_predictions(model)
        n = len(reference)
        b_ref, b_other = int(sum(reference & ~other)), int(sum(~reference & other))
        discordant = b_ref + b_other
        # Standard continuity-corrected McNemar statistic. Zero discordance gives p=1.
        chi2 = (abs(b_ref - b_other) - 1) ** 2 / discordant if discordant else 0.0
        delta = (b_ref - b_other) / n
        se = np.sqrt(max(0, discordant / n - delta ** 2) / n)
        rows.append(dict(model=model, n=n, reference_only=b_ref, comparator_only=b_other,
                         chi2=chi2, p_raw=stats.chi2.sf(chi2, 1), difference_pp=delta * 100,
                         ci_low_pp=(delta - stats.norm.ppf(.975) * se) * 100,
                         ci_high_pp=(delta + stats.norm.ppf(.975) * se) * 100))
    result = pd.DataFrame(rows)
    ranked = result.p_raw.sort_values()
    result["p_holm"] = (ranked * np.arange(len(ranked), 0, -1)).cummax().clip(upper=1)
    return result


def summarize_cv(output, assignments, models=CV):
    files = sorted((output / "cv").glob("*/oof.csv"))
    if not files:
        return
    oof = pd.concat([pd.read_csv(path, dtype={"patient_id": str}) for path in files], ignore_index=True)
    oof.to_csv(output / "oof_predictions.csv", index=False)
    rows = [dict(model=model, fold=fold, **calculate(table)[0])
            for (model, fold), table in oof.groupby(["model", "fold"])]
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(output / "cv_fold_metrics.csv", index=False)
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    per_fold.groupby("model")[metrics].agg(["mean", "std"]).to_csv(output / "Table_09_cv.csv")
    if set(models) <= set(oof.model):
        pairwise(oof, assignments, [m for m in models if m != "vit_l_16"]).to_csv(
            output / "Table_10_mcnemar.csv", index=False)


def wilson(k, n):
    if not n:
        return np.nan, np.nan
    z = stats.norm.ppf(.975)
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return center - half, center + half


def clustered_accuracy(frame, seed, repeats=2000):
    if frame.patient_id.isna().any() or frame.patient_id.eq("").any():
        raise ValueError("Patient IDs are required for a clustered interval")
    clusters = frame.assign(correct=frame.label.eq(frame.prediction)).groupby("patient_id").correct.agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(clusters), size=(repeats, len(clusters)))
    scores = clusters["sum"].to_numpy()[idx].sum(axis=1) / clusters["size"].to_numpy()[idx].sum(axis=1)
    return np.quantile(scores, [.025, .975]).tolist()

