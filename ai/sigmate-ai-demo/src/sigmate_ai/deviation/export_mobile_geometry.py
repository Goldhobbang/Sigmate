"""Export the normal-only shared-17 range-of-motion calibration for Flutter."""
import json
import numpy as np

from . import pushup_trial, rehab26
from .model import view_of
from sigmate_ai.coach.geometry import primary


def range_deficit(features, exercise):
    trace = primary(features, exercise)
    middle = np.sort(trace[6:42][np.isfinite(trace[6:42])])
    top = np.r_[trace[:6], trace[42:]]
    if len(middle) < 12 or np.isfinite(top).sum() < 6:
        return None
    return float(np.mean(middle[:5]) - np.nanmean(top))


def main():
    profiles = {}
    for exercise in ('squat', 'push_up'):
        rows = rehab26.read_rows()[0] if exercise == 'squat' else pushup_trial.load()
        # The production pilot uses only the established non-test calibration participants.
        calibration = [
            r for r in rows if not r['bad'] and
            (r['subject'] in {'p02', 'p03'} if exercise == 'squat' else r['split'] == 'validation')
        ]
        samples = [(view_of(p), range_deficit(f, exercise)) for p, f in (r['prepared'] for r in calibration)]
        profiles[exercise] = {}
        for view in ('all', 'front', 'side', 'diagonal'):
            values = [x for v, x in samples if x is not None and (view == 'all' or view == v)]
            if len(values) >= 16:
                profiles[exercise][view] = {'center': float(np.median(values)),
                    'q95': float(np.quantile(values, .95, method='higher')), 'n': len(values)}
    path = rehab26.REPO / 'apps/mobile/assets/deviation/normal-bundle.json'
    bundle = json.loads(rehab26.BASE.read_text())
    bundle['range_of_motion'] = profiles
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(bundle, ensure_ascii=False, separators=(',', ':')) + '\n')
    pending.replace(path)
    print(profiles)


if __name__ == '__main__':
    main()
