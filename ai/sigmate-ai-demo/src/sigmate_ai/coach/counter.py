"""Streaming adaptive hysteresis counter shared by evaluation and video runtime."""
from collections import deque
import numpy as np

class AdaptiveCounter:
    def __init__(self, fps=30, min_range=18, fraction=.35, confirm=2, max_gap_seconds=1.0):
        self.fps=fps;self.min_range=min_range;self.fraction=fraction;self.confirm=confirm;self.max_gap_seconds=max_gap_seconds
        self.reset()

    def reset(self):
        self.history=deque(maxlen=max(30,int(self.fps*12)))
        self.smooth=deque(maxlen=5);self.count=0;self.phase="unknown"
        self.pending=None;self.pending_n=0;self.frame=0
        self.last_rep=-int(self.fps);self.top=None;self.bottom=None
        self.armed=False;self.gap=0;self.low_frame=None;self.start_frame=None
        self.extreme=None

    def update(self,value):
        self.frame+=1
        if value is None or not np.isfinite(value):
            self.pending=None;self.pending_n=0;self.gap+=1
            if self.gap>int(self.fps*self.max_gap_seconds):
                self.armed=False;self.phase="unknown";self.smooth.clear()
                self.history.clear();self.extreme=None;self.start_frame=None
            return False
        self.gap=0;self.smooth.append(float(value));v=float(np.median(self.smooth))
        self.history.append(v)
        if len(self.history)<8:return False
        low,high=np.percentile(self.history,[10,90])
        if high-low<self.min_range:return False
        # Hysteresis learns observed range, retaining a generous extended threshold.
        self.bottom=float(low+(high-low)*self.fraction)
        self.top=float(high-(high-low)*self.fraction)
        target="flexed" if v<=self.bottom else "extended" if v>=self.top else None
        if target is None:self.pending=None;self.pending_n=0;return False
        if self.pending==target:self.pending_n+=1
        else:self.pending=target;self.pending_n=1
        if self.pending_n<self.confirm:return False
        if target==self.phase:return False
        previous=self.phase;self.phase=target
        if target=="flexed":
            self.armed=True;self.low_frame=self.frame
            return False
        if self.start_frame is None:self.start_frame=self.frame
        if previous=="flexed" and self.armed and self.frame-self.last_rep>=self.fps*.65:
            self.count+=1;self.last_rep=self.frame;self.armed=False
            return True
        return False
