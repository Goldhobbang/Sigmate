import warnings
from pathlib import Path
import numpy as np
from sigmate_ai.coach.counter import AdaptiveCounter
from sigmate_ai.coach.reference import (load_reference,LiveCoach,summarize,
    synthetic_bad,frontal_view,depth_error,finite_mean)
from sigmate_ai.drawing import content_rect,draw_status

ROOT=Path(__file__).resolve().parents[1]/"artifacts/mmfit"
def reference(exercise):
    return load_reference(ROOT/f"{exercise}.json")

def test_three_cycles_survive_165_missing_frames_without_phantom_counts():
    c=AdaptiveCounter()
    values=145+22*np.cos(np.linspace(0,6*np.pi,430))
    mask=np.random.default_rng(8).choice(430,165,replace=False)
    values[mask]=np.nan
    for v in values:c.update(v)
    assert c.count==3
    for _ in range(60):c.update(np.nan)
    for _ in range(40):c.update(167)
    assert c.count==3

def test_one_visible_arm_can_count_without_whole_body_gate():
    ref=reference("push_up");p=np.asarray(ref["pose_mean"])
    coach=LiveCoach(ref)
    # Face, hips and other arm hidden: the observed elbow chain still counts.
    for frame in np.tile(p,(3,1,1)):
        partial=np.full((17,2),np.nan);partial[[5,7,9]]=frame[[5,7,9]]
        with warnings.catch_warnings():
            warnings.simplefilter("error",RuntimeWarning)
            coach.update(partial)
    assert coach.counter.count>=2

def test_profile_valgus_is_withheld():
    ref=reference("squat");p=np.asarray(ref["pose_mean"]).copy()
    # Almost overlapping left/right shoulders/hips represent profile projection.
    for left,right in [(5,6),(11,12)]:
        mid=(p[:,left]+p[:,right])/2
        p[:,left]=mid+[.02,0];p[:,right]=mid-[.02,0]
    assert not frontal_view(p).any()
    p=synthetic_bad(p,"squat","knees_in")
    assert "knees_in" not in {e["type"] for e in summarize(p,ref)["errors"]}

def test_depth_and_rom_paths_detect_geometric_shallow_sequences():
    for exercise,kind in [("squat","shallow"),("push_up","short_rom")]:
        ref=reference(exercise);p=np.asarray(ref["pose_mean"])
        bad=synthetic_bad(p,exercise,kind,severity=1.3)
        assert depth_error(bad,ref)
        assert kind in {e["type"] for e in summarize(bad,ref)["errors"]}

def test_pushup_hip_and_depth_live_cues_fire():
    ref=reference("push_up");p=np.asarray(ref["pose_mean"])
    for kind,cue in [("hips_sag","엉덩이를 더 올려요!"),
                     ("hips_high","엉덩이를 조금 내려요!"),
                     ("short_rom","가슴을 더 내려요!")]:
        coach=LiveCoach(ref);cues=set()
        bad=synthetic_bad(p,"push_up",kind,severity=1.3)
        for frame in np.tile(bad,(4,1,1)):
            cues.update(coach.update(frame)["cues"])
        assert cue in cues,(kind,cues)

def test_no_empty_slice_warnings_and_letterboxed_readability():
    with warnings.catch_warnings():
        warnings.simplefilter("error",RuntimeWarning)
        assert np.isnan(finite_mean([np.nan,np.nan]))
    image=np.zeros((480,640,3),np.uint8);image[:,200:440]=80
    area=content_rect(image)
    assert area==(200,0,440,480)
    draw_status(image,["Count 3","Keep going"],area)
    assert image[:,:195].max()==0
    assert image[:,200:440].max()>200

def test_front_view_elbow_flare_live_path_fires():
    ref=reference("push_up");p=np.asarray(ref["pose_mean"]).copy()
    for l,r in [(5,6),(11,12)]:
        center=(p[:,l]+p[:,r])/2
        p[:,l]=center+[.7,0];p[:,r]=center-[.7,0]
    p[:,7,0]=6;p[:,8,0]=-6
    assert frontal_view(p).all()
    coach=LiveCoach(ref);cues=set()
    for frame in p:cues.update(coach.update(frame)["cues"])
    assert "팔꿈치를 몸쪽으로!" in cues
