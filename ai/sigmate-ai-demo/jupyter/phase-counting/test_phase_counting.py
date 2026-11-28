"""Behavior tests: complete cycles, partial starts, gaps, jitter, and timing."""
from pathlib import Path
import json,tempfile,unittest
import numpy as np
from phase_model import PhaseModel,STATES
from phase_counter import PhaseCounter,CounterConfig
from phase_features import FEATURE_CONTRACT,AngleObserver,ActorContinuity


class CountingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)

    def model(self,exercise='squat'):
        p=Path(self.tmp.name)/(exercise+'.json')
        p.write_text(json.dumps(dict(schema='sigmate-phase-gmm-v1',exercise=exercise,labels=STATES[exercise],
          feature_contract=FEATURE_CONTRACT,means_degrees=[80,170],weights=[.5,.5],shared_variance_degrees_squared=150,
          counter_config={})),encoding='utf-8')
        return PhaseModel(p)

    def play(self,angles,fps=15,exercise='squat'):
        counter=PhaseCounter(self.model(exercise))
        rows=[counter.update(a,i/fps) for i,a in enumerate(angles)]
        return counter,rows

    def cycles(self,fps=15,seconds=4.5):
        t=np.arange(round(seconds*fps)+1)/fps
        angles=np.where(t<4,125+45*np.cos(np.pi*t),170.)
        return angles

    def test_two_full_cycles_both_exercises(self):
        for exercise in STATES:
            c,rows=self.play(self.cycles(),exercise=exercise)
            self.assertEqual(c.count,2)
            self.assertEqual([e['cycle'] for e in c.events],[[STATES[exercise][1],STATES[exercise][0],STATES[exercise][1]]]*2)
            self.assertEqual(sum(r['counted'] for r in rows),2)

    def test_low_start_is_not_a_complete_repetition(self):
        c,_=self.play([80.]*10+[170.]*20)
        self.assertEqual(c.count,0)

    def test_static_poses_never_increment(self):
        for angle in (80.,125.,170.):
            c,_=self.play([angle]*600);self.assertEqual(c.count,0)

    def test_one_frame_jitter_is_not_a_cycle(self):
        a=[170.]*15
        for _ in range(10):a += [80.]+[170.]*5
        c,_=self.play(a);self.assertEqual(c.count,0)

    def test_missing_pose_does_not_bridge_a_cycle(self):
        c,_=self.play([170.]*15+[80.]*15+[None]*15+[170.]*15)
        self.assertEqual(c.count,0)

    def test_timestamp_gap_does_not_bridge_a_cycle(self):
        c=PhaseCounter(self.model())
        for i,a in enumerate([170.]*15+[80.]*15):c.update(a,i/15)
        for i in range(15):c.update(170.,5+i/15)
        self.assertEqual(c.count,0)

    def test_identity_change_does_not_bridge_a_cycle(self):
        c=PhaseCounter(self.model())
        for i,a in enumerate([170.]*15+[80.]*15+[170.]*15):c.update(a,i/15,identity_changed=i==30)
        self.assertEqual(c.count,0)

    def test_rest_at_top_does_not_timeout_next_repetition(self):
        c,_=self.play([170.]*450+list(self.cycles(seconds=2.5)))
        self.assertEqual(c.count,1)

    def test_long_bottom_hold_is_not_a_completed_cycle(self):
        c,_=self.play([170.]*15+[80.]*210+[170.]*15)
        self.assertEqual(c.count,0)

    def test_nonmonotonic_timestamp_raises_without_counting(self):
        c=PhaseCounter(self.model());c.update(170.,1.)
        with self.assertRaises(ValueError):c.update(80.,1.)
        with self.assertRaises(ValueError):c.update(80.,.5)
        self.assertEqual(c.count,0)

    def test_nonfinite_and_missing_observations_are_withheld(self):
        c,rows=self.play([None,np.nan,np.inf,-10,181])
        self.assertEqual(c.count,0);self.assertTrue(all(not r['observation_valid'] for r in rows))

    def test_fps_does_not_change_cycle_count(self):
        for fps in (10,15,30,60):
            c,_=self.play(self.cycles(fps),fps=fps)
            self.assertEqual(c.count,2)

    def test_future_frames_do_not_change_past_outputs(self):
        angles=self.cycles();_,short=self.play(angles[:37]);_,long=self.play(angles)
        self.assertEqual(short,long[:37])

    def test_reset_clears_all_session_state(self):
        c,_=self.play(self.cycles());c.reset()
        self.assertEqual(c.count,0);self.assertEqual(c.events,[]);self.assertIsNone(c.state)

    def test_json_model_has_monotonic_extended_probability(self):
        model=self.model();p=[model.probabilities(a)['stand'] for a in range(181)]
        self.assertTrue(np.all(np.diff(p)>=0));self.assertEqual(model.predict(80)['state'],'sit');self.assertEqual(model.predict(170)['state'],'stand')

    def test_mirrored_side_view_has_same_joint_angle(self):
        p=np.zeros((33,3));p[11,:2]=[.3,.4];p[13,:2]=[.3,.6];p[15,:2]=[.5,.6];p[23,:2]=[.7,.4]
        confidence=np.zeros(33);confidence[[11,13,15,23]]=1.
        first=AngleObserver('push_up').update(p,confidence,confidence,0.,1.)
        p[:,0]=1-p[:,0];second=AngleObserver('push_up').update(p,confidence,confidence,0.,1.)
        self.assertAlmostEqual(first.angle,90.);self.assertAlmostEqual(first.angle,second.angle)

    def test_wrong_exercise_labels_are_rejected(self):
        model=self.model();c=model.contract;c['labels']=['down','up'];model.path.write_text(json.dumps(c))
        with self.assertRaises(ValueError):PhaseModel(model.path)

    def test_service_streaming_api_matches_offline_archive(self):
        from phase_runtime import PhaseSession
        from phase_video import count_archive,PIPELINE_VERSION,POSE_SHA256
        model=self.model('push_up');session=PhaseSession('push_up',self.tmp.name)
        angles=self.cycles();n=len(angles);p=np.zeros((n,33,3),np.float32)
        height=2*.21*np.sin(np.radians(angles)/2)
        for s,e,w,h in [(11,13,15,23),(12,14,16,24)]:
            p[:,w,:2]=[.3,.8];p[:,s,0]=.3;p[:,s,1]=.8-height
            p[:,e,0]=.3+np.sqrt(np.maximum(.21**2-(height/2)**2,0));p[:,e,1]=.8-height/2
            p[:,h,0]=.7;p[:,h,1]=p[:,s,1]+.01
        scores=np.ones((n,33));times=np.arange(n)/15
        live=[session.update(image=p[i],visibility=scores[i],presence=scores[i],timestamp_seconds=float(t),aspect_ratio=1.) for i,t in enumerate(times)]
        archive=Path(self.tmp.name)/'test.npz'
        np.savez(archive,image=p,visibility=scores,presence=scores,detected=np.ones(n,bool),aspect_ratio=np.array(1.),timestamps_ms=times*1000,identity_break=np.zeros(n,bool),pipeline_version=PIPELINE_VERSION,pose_model_sha256=POSE_SHA256,exercise='push_up')
        offline=count_archive(archive,model)
        self.assertEqual(offline['count'],2)
        self.assertEqual([r['state'] for r in live],[r['state'] for r in offline['timeline']])
        self.assertEqual([r['count'] for r in live],[r['count'] for r in offline['timeline']])
        self.assertEqual(session.counter.events,offline['events'])

    def test_changed_person_id_resets_service_count(self):
        from phase_runtime import PhaseSession
        self.model('push_up');session=PhaseSession('push_up',self.tmp.name)
        session.person_id='one';session.counter.count=3
        result=session.update(image=None,visibility=None,presence=None,timestamp_seconds=1.,aspect_ratio=1.,detected=False,person_id='two')
        self.assertEqual(result['count'],0);self.assertEqual(result['state'],'unknown')

    def test_vertical_squat_motion_is_not_a_person_change(self):
        tracker=ActorContinuity();confidence=np.ones(33);p=np.zeros((33,3))
        p[[11,12],:2]=[.4,.2];p[[23,24],:2]=[.5,.4]
        self.assertFalse(tracker.update(p,confidence,confidence,0.))
        p[:,1]+=.25
        self.assertFalse(tracker.update(p,confidence,confidence,.1))

    def test_large_horizontal_actor_jump_breaks_continuity(self):
        tracker=ActorContinuity();confidence=np.ones(33);p=np.zeros((33,3))
        p[[11,12],:2]=[.2,.2];p[[23,24],:2]=[.3,.4]
        self.assertFalse(tracker.update(p,confidence,confidence,0.))
        p[:,0]+=.5
        self.assertTrue(tracker.update(p,confidence,confidence,.1))

    def test_brief_missing_frame_preserves_two_real_low_observations(self):
        config=CounterConfig(smoothing_time_constant=.001,maximum_angle_speed_degrees_per_second=2000.,minimum_cycle_seconds=.3)
        counter=PhaseCounter(self.model(),config)
        sequence=[170.]*10+[80.,None,80.]+[170.]*10
        for i,a in enumerate(sequence):counter.update(a,i/10)
        self.assertEqual(counter.count,1)

    def test_invalid_frames_alone_never_confirm_a_new_state(self):
        config=CounterConfig(smoothing_time_constant=.001,maximum_angle_speed_degrees_per_second=2000.)
        counter=PhaseCounter(self.model(),config)
        sequence=[170.]*10+[80.,None,None,None]+[170.]*15
        for i,a in enumerate(sequence):counter.update(a,i/10)
        self.assertEqual(counter.count,0)

    def test_fast_complete_rep_uses_top_transition_period(self):
        # A descending joint remains confidently high for part of the movement.
        # Measuring from its LAST high frame incorrectly rejects this full rep.
        for exercise in STATES:
            c,_=self.play([170.]*15+[150.,120.]+[70.]*3+[120.,150.]+[170.]*10,exercise=exercise)
            self.assertEqual(c.count,1)
            self.assertLess(c.events[0]['active_window_seconds'],c.config.minimum_cycle_seconds)
            self.assertGreaterEqual(c.events[0]['transition_period_seconds'],c.config.minimum_cycle_seconds)

    def test_repeated_subminimum_transition_periods_are_rejected(self):
        config=CounterConfig(smoothing_time_constant=.001,maximum_angle_speed_degrees_per_second=20000.)
        c=PhaseCounter(self.model(),config)
        sequence=([170.]*3+[80.]*3)*8+[170.]*3
        for i,a in enumerate(sequence):c.update(a,i/20.)
        self.assertEqual(c.count,0)

    def test_cycle_period_anchor_is_cleared_after_interruption(self):
        c,_=self.play([170.]*30)
        self.assertIsNotNone(c.high_transition_time)
        c.interrupt()
        self.assertIsNone(c.high_transition_time)
        for i,a in enumerate([80.]*15+[170.]*15):c.update(a,3.+i/15.)
        self.assertEqual(c.count,0)


if __name__=='__main__':unittest.main(verbosity=2)
