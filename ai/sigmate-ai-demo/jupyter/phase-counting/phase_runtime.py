"""Streaming entry point for a service that already supplies MediaPipe landmarks."""
from pathlib import Path
from phase_model import PhaseModel
from phase_features import AngleObserver,ActorContinuity
from phase_counter import PhaseCounter


class PhaseSession:
    def __init__(self,exercise,model_dir=None,*,view='side'):
        if view!='side':raise ValueError('Only side-view input is supported by this model')
        self.model=PhaseModel(Path(model_dir or Path(__file__).parent/'models')/(exercise+'.json'))
        self.observer=AngleObserver(exercise);self.counter=PhaseCounter(self.model);self.person_id=None
        self.continuity=ActorContinuity()

    def reset(self):
        self.counter.reset();self.observer.reset();self.person_id=None
        self.continuity=ActorContinuity()

    def update(self,*,image,visibility,presence,timestamp_seconds,aspect_ratio,detected=True,person_id=None,identity_changed=False):
        if person_id is not None and self.person_id is not None and person_id!=self.person_id:
            self.reset()
        if person_id is not None:self.person_id=person_id
        if identity_changed:self.continuity=ActorContinuity()
        identity_changed=identity_changed or self.continuity.update(image,visibility,presence,float(timestamp_seconds),detected)
        if identity_changed:self.observer.reset()
        o=self.observer.update(image,visibility,presence,float(timestamp_seconds),aspect_ratio,detected)
        row=self.counter.update(o.angle,timestamp_seconds,valid=detected,identity_changed=identity_changed or o.reason=='side_changed')
        row.update(person_id=self.person_id,side=o.side,joint_confidence=o.confidence,observation_reason=o.reason)
        return row
