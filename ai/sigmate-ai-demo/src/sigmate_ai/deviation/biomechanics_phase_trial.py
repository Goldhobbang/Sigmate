"""Test persistent phase residuals and a DTW blend without fitting on error labels."""
import argparse

import numpy as np

from . import biomechanics as geo, biomechanics_trial as trial, rehab26
from .biomechanics_calibration import ANCHOR_METHOD, normalize
from .model import DeviationPredictor
from sigmate_ai.coach.reference import save_json


def run(exercise):
    feet = exercise == "squat"
    rows = trial.prepare_rows(exercise, with_feet=feet, phase_envelope=True)
    x = trial.measure_matrix(rows, exercise, feet)
    setup = trial.read_setup(rows)
    views = np.asarray([r["view"] for r in rows])
    method = ANCHOR_METHOD[exercise]
    variants = {"phase_envelope": [], "phase_mean_dtw": [], "phase_mean_dtw_view_q95": []}
    audit = []
    for fold, parts in enumerate(trial.splits(rows, exercise), 1):
        fit, cal, test = [
            np.array(sorted(i for i in group if k == 2 or not rows[i]["bad"]))
            for k, group in enumerate(parts)
        ]
        selected = np.r_[cal, test]
        from_model, inferred = trial.score_all(
            {r: a[selected] for r, a in x.items()}, setup[selected],
            {r: a[fit] for r, a in x.items()}, setup[fit], views[fit], exercise)
        measurements = np.array([v for v, _ in from_model[method]])
        ranks = [r for _, r in from_model[method]]
        path = rehab26.RUN / f"fold-{fold}.json" if feet else rehab26.BASE
        predictor = DeviationPredictor(path)
        raw_dtw = np.array([predictor.predict(rows[i]["pose"], exercise)["deviation_score"] for i in selected],
                           dtype=float)
        if not np.isfinite(raw_dtw).all():
            raise ValueError("DTW score missing from a quality-filtered repetition")
        quantile = lambda values: trial.percentile(values[:len(cal)], .95)
        phase_score = measurements / quantile(measurements)
        dtw_score = raw_dtw / quantile(raw_dtw)
        # Geometric averaging limits the effect of a single very large residual.
        blend = np.sqrt((.1+phase_score)*(.1+dtw_score))-.1
        variants["phase_envelope"].extend(
            (rows[i], value, rank) for i, value, rank in zip(test, phase_score[len(cal):], ranks[len(cal):]))
        variants["phase_mean_dtw"].extend(
            (rows[i], value, rank) for i, value, rank in zip(test, blend[len(cal):]/quantile(blend), ranks[len(cal):]))
        view_norm = normalize(blend[len(cal):], blend[:len(cal)], inferred[len(cal):],
                              inferred[:len(cal)], np.array([rows[i]["subject"] for i in cal]), "view")
        variants["phase_mean_dtw_view_q95"].extend(
            (rows[i], value, rank) for i, value, rank in zip(test, view_norm, ranks[len(cal):]))
        audit.append(dict(fold=fold, q95_phase=quantile(measurements), q95_dtw=quantile(raw_dtw),
                          q95_blend=quantile(blend)))
        print("PHASE FOLD", exercise, fold, flush=True)
    result = dict(folds=audit, methods={k: trial.summarize(v, exercise) for k, v in variants.items()})
    save_json(trial.OUT / (exercise+"-phase.json"), result)
    print(exercise, {k: v["overall"] for k, v in result["methods"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exercise", choices=geo.RULES, required=True)
    run(parser.parse_args().exercise)
