"""Two fixed diagnostics: whole-repetition DTW cue gate and rank-four PCA reconstruction."""
import json
import numpy as np
from sklearn.decomposition import PCA

from . import phase_trial as trial
from . import rehab26, pushup_trial
from .model import DeviationPredictor
from sigmate_ai.coach.reference import save_json


def reconstruction(rows, exercise):
    cols = trial.COLUMNS[exercise]
    x = np.stack([trial.describe(r, exercise)[0] for r in rows])
    people = sorted({r["subject"] for r in rows})
    scores = np.full(len(rows), np.nan)
    folds = 5 if exercise == "squat" else 1
    for fold in range(folds):
        if folds == 5:
            roles = rehab26.fold_roles(people, fold)
            masks = [np.array([r["subject"] in group for r in rows]) for group in roles]
        else:
            masks = [np.array([r["split"] == role for r in rows]) for role in ("train", "validation", "test")]
        good = np.array([not r["bad"] for r in rows])
        train, calibration, test = masks[0] & good, masks[1] & good, masks[2]
        center, scale, _ = trial.fit_group(x[train], trial.FLOORS[cols])
        z = ((x - center) / scale).reshape(len(rows), -1)
        observed = np.isfinite(z)
        z = np.where(observed, z, 0)
        pca = PCA(n_components=4, svd_solver="full").fit(z[train])
        residual = np.abs(z - pca.inverse_transform(pca.transform(z)))
        residual[~observed] = np.nan
        raw = np.nanmax(residual, axis=1)
        scores[test] = raw[test] / np.quantile(raw[calibration], .95, method="higher")
    test = np.isfinite(scores)
    return trial.metrics([r["bad"] for r, use in zip(rows, test) if use], scores[test], scores[test] > 1)


def dtw_gate(rows, exercise):
    if exercise == "squat":
        cached = json.loads((rehab26.DATA / "heldout-predictions.json").read_text())
        values = [(r["bad"], r["deviation_score"], r["cue_count"] > 0)
                  for r in cached if r["model"] == "rehab26"]
    else:
        model = DeviationPredictor(rehab26.BASE)
        values = []
        for r in rows:
            if r["split"] == "test":
                pred = model.predict(r["pose"], exercise)
                values.append((r["bad"], pred["deviation_score"], bool(pred["joint_phase_feedback"])))
    labels, score, cue = map(np.asarray, zip(*values))
    return {name: trial.metrics(labels, score, alarms)
            for name, alarms in [("original", cue), ("overall_gate", cue & (score > 100))]}


def main():
    out = {}
    for ex in ("squat", "push_up"):
        rows = rehab26.read_rows()[0] if ex == "squat" else pushup_trial.load()
        out[ex] = dict(dtw=dtw_gate(rows, ex), reconstruction=reconstruction(rows, ex))
    save_json(trial.OUT / "diagnostics.json", out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
