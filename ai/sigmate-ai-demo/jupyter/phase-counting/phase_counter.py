"""Online complete-cycle counting with time confirmation and missing-pose resets."""
from dataclasses import dataclass,asdict
import math
from phase_model import STATES

COUNTER_VERSION='complete-cycle-period-v2'

@dataclass(frozen=True)
class CounterConfig:
    minimum_model_confidence:float=.8
    confirm_seconds:float=.06
    minimum_observations:int=2
    confirmation_gap_tolerance_seconds:float=.2
    minimum_cycle_seconds:float=.6
    maximum_cycle_seconds:float=12.
    maximum_missing_seconds:float=.6
    smoothing_time_constant:float=.1
    maximum_angle_speed_degrees_per_second:float=900.


class PhaseCounter:
    def __init__(self,model,config=None):
        self.model=model;self.exercise=model.exercise;self.low,self.high=STATES[self.exercise]
        self.config=config or CounterConfig(**model.contract.get('counter_config',{}))
        c=self.config
        if not (.5<c.minimum_model_confidence<1 and c.confirm_seconds>=0 and c.minimum_observations>=1 and 0<c.confirmation_gap_tolerance_seconds<=c.maximum_missing_seconds and 0<c.minimum_cycle_seconds<c.maximum_cycle_seconds and c.maximum_missing_seconds>0 and c.smoothing_time_constant>0 and c.maximum_angle_speed_degrees_per_second>0):raise ValueError('Invalid counter configuration')
        self.reset()

    def reset(self):
        self.count=0;self.events=[];self.last_timestamp=None;self.last_valid_timestamp=None
        self._clear_cycle()

    def _clear_cycle(self):
        self.state=None;self.pending=None;self.pending_since=None;self.pending_observations=0
        self.stage='await_start';self.cycle_start=None;self.low_time=None;self.high_transition_time=None
        self.smoothed=None;self.previous_raw=None;self.previous_raw_time=None

    def interrupt(self):
        self._clear_cycle();self.last_valid_timestamp=None

    def update(self,angle,timestamp,*,valid=True,identity_changed=False):
        t=float(timestamp)
        if not math.isfinite(t) or t<0:raise ValueError('Timestamp must be finite and nonnegative')
        if self.last_timestamp is not None and t<=self.last_timestamp:raise ValueError('Timestamps must strictly increase')
        self.last_timestamp=t;c=self.config;reason='observed';event=None
        if identity_changed:self.interrupt();reason='identity_changed'
        finite=angle is not None and math.isfinite(float(angle)) and 0<=float(angle)<=180
        if not valid or not finite:
            if self.last_valid_timestamp is None or t-self.last_valid_timestamp>c.confirmation_gap_tolerance_seconds:
                self.pending=None;self.pending_observations=0
            if self.last_valid_timestamp is not None and t-self.last_valid_timestamp>c.maximum_missing_seconds:
                self.interrupt();reason='pose_lost_cycle_reset'
            else:reason='pose_missing'
            return self._result(t,None,None,False,reason,event)
        raw=float(angle)
        if self.last_valid_timestamp is not None and t-self.last_valid_timestamp>c.maximum_missing_seconds:
            self.interrupt();reason='sampling_gap_cycle_reset'
        if self.previous_raw_time is not None:
            speed=abs(raw-self.previous_raw)/(t-self.previous_raw_time)
            if speed>c.maximum_angle_speed_degrees_per_second:
                self.pending=None;self.pending_observations=0
                return self._result(t,raw,None,False,'angle_jump_rejected',None)
        dt=t-self.last_valid_timestamp if self.last_valid_timestamp is not None else None
        if dt is not None and dt>c.confirmation_gap_tolerance_seconds:
            self.pending=None;self.pending_observations=0
        self.previous_raw=raw;self.previous_raw_time=t;self.last_valid_timestamp=t
        alpha=1. if dt is None else 1-math.exp(-dt/c.smoothing_time_constant)
        self.smoothed=raw if self.smoothed is None else self.smoothed+alpha*(raw-self.smoothed)
        prediction=self.model.predict(self.smoothed)
        candidate=prediction['state'] if prediction['confidence']>=c.minimum_model_confidence else None
        if candidate is None:
            self.pending=None;self.pending_observations=0
        else:
            if self.pending!=candidate:
                self.pending=candidate;self.pending_since=t;self.pending_observations=1
            else:self.pending_observations+=1
            confirmed=self.pending_observations>=c.minimum_observations and t-self.pending_since+1e-9>=c.confirm_seconds
            if confirmed and self.state!=candidate:
                self.state=candidate
                if candidate==self.high:
                    if self.stage=='await_finish':
                        elapsed=t-self.cycle_start
                        # Top-to-top confirmation period includes the descent that
                        # precedes loss of high-state confidence. The active window
                        # is shorter and must not be used as the minimum period.
                        period=t-self.high_transition_time if self.high_transition_time is not None else elapsed
                        if period>=c.minimum_cycle_seconds and elapsed<=c.maximum_cycle_seconds:
                            self.count+=1;event=dict(count=self.count,start_seconds=self.cycle_start,bottom_seconds=self.low_time,end_seconds=t,cycle=[self.high,self.low,self.high],transition_period_seconds=period,active_window_seconds=elapsed)
                            self.events.append(event)
                        else:reason='cycle_duration_rejected'
                    self.stage='await_low';self.cycle_start=t;self.low_time=None;self.high_transition_time=t
                elif self.stage=='await_low':
                    self.stage='await_finish';self.low_time=t
        if self.stage=='await_low' and candidate==self.high and self.state==self.high:
            # Waiting at the top is rest time, not part of the next repetition.
            self.cycle_start=t
        if self.cycle_start is not None and t-self.cycle_start>c.maximum_cycle_seconds:
            self.stage='await_start';self.cycle_start=None;self.low_time=None
            # A held top pose can establish a new baseline; no count is emitted.
            if candidate==self.high and self.state==self.high:
                self.stage='await_low';self.cycle_start=t
        return self._result(t,raw,prediction,candidate is not None,reason,event)

    def _result(self,t,raw,prediction,confident,reason,event):
        return dict(exercise=self.exercise,timestamp_seconds=t,state=self.state or 'unknown',
                    predicted_state=prediction['state'] if prediction else None,
                    count=self.count,counted=event is not None,event=event,
                    confidence=prediction['confidence'] if prediction else None,
                    probabilities=prediction['probabilities'] if prediction else None,
                    observation_valid=prediction is not None,confident_observation=confident,
                    angle_degrees=raw,smoothed_angle_degrees=self.smoothed,reason=reason,
                    confidence_is_calibrated=False,counter_version=COUNTER_VERSION)

    def configuration(self):return asdict(self.config)
