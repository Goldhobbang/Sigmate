import numpy as np
from sigmate_ai.coach.geometry import (mmfit_pose, MM2D, MM3D, normalize,
    features, dtw, mediapipe_pose, fill_gaps, resample, primary)
from sigmate_ai.coach.counter import AdaptiveCounter
from sigmate_ai.coach.reference import error_flags, RULES

def test_dataset_frame_ids_and_joint_mapping():
    a=np.arange(2*4*19,dtype=float).reshape(2,4,19)
    frames,p=mmfit_pose(a)
    np.testing.assert_array_equal(frames,a[0,:,0])
    np.testing.assert_array_equal(p[:,5,0],a[0,:,MM2D[5]+1])
    a=np.arange(3*4*18,dtype=float).reshape(3,4,18)
    frames,p=mmfit_pose(a,3)
    assert np.isnan(p[:,1:5]).all()
    np.testing.assert_array_equal(p[:,11,2],a[2,:,MM3D[11]+1])

def test_normalization_translation_scale_and_mirror():
    rng=np.random.default_rng(4);p=rng.normal(size=(20,17,2))
    np.testing.assert_allclose(normalize(p),normalize(p*3+[100,200]),atol=1e-12)
    q=p.copy();q[...,0]*=-1
    np.testing.assert_allclose(normalize(p),normalize(q),atol=1e-12)
    np.testing.assert_allclose(features(p)[:,:6],features(p*4+[100,200])[:,:6],atol=1e-10)

def test_dtw_temporal_alignment_and_missing_channels():
    t=np.linspace(0,2*np.pi,48)
    a=np.column_stack([np.sin(t),np.cos(t),np.full(48,np.nan)])
    d,path=dtw(a,a)
    assert d==0 and path[0]==(0,0) and path[-1]==(47,47)
    b=np.column_stack([np.sin(t**1.03),np.cos(t**1.03),np.full(48,np.nan)])
    assert dtw(a,b)[0]<.15

def test_adaptive_counter_shallow_reps_jitter_and_occlusion():
    c=AdaptiveCounter()
    # Never reaches the old fixed 95-degree pushup threshold.
    signal=145+22*np.cos(np.linspace(0,20*np.pi,901))
    for v in signal:c.update(v)
    assert c.count==10
    for _ in range(100):c.update(166+np.random.default_rng(_).normal(0,.2))
    assert c.count==10
    for _ in range(20):c.update(np.nan)
    for _ in range(30):c.update(167)
    assert c.count==10

def test_short_gap_interpolation_does_not_bridge_long_occlusion():
    p=np.ones((20,17,2));p[2:4,5]=np.nan;p[7:18,5]=np.nan
    q=fill_gaps(p)
    assert np.isfinite(q[2:4,5]).all() and np.isnan(q[7:18,5]).all()

def test_directional_errors_and_joint_mapping():
    ref={"exercise":"push_up","k":3,"feature_mean":np.zeros((48,11)),
         "feature_std":np.ones((48,11))}
    delta=np.zeros((48,11));delta[:,10]=4
    flags=error_flags(delta,ref)
    assert flags["hips_sag"].all() and not flags["hips_high"].any()
    delta[:,10]=-4;flags=error_flags(delta,ref)
    assert flags["hips_high"].all() and not flags["hips_sag"].any()
    assert next(r[3] for r in RULES["push_up"] if r[0]=="hips_sag")==[11,12]
    delta[:]=np.nan
    assert not any(x.any() for x in error_flags(delta,ref).values())

def test_pixel_aspect_and_visibility():
    from types import SimpleNamespace
    points=[SimpleNamespace(x=.5,y=.25,visibility=1) for _ in range(33)]
    p=mediapipe_pose(points,640,480)
    np.testing.assert_array_equal(p[0],[320,120])
    points[11].visibility=.1
    assert np.isnan(mediapipe_pose(points,640,480)[5]).all()

def test_existing_webcam_cli_exposes_video_reference_mode():
    import importlib.util
    from pathlib import Path
    source=Path(__file__).resolve().parents[1]/"webcam_demo.py"
    spec=importlib.util.spec_from_file_location("sigmate_demo_cli",source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    args=module.parse_args(["--source","demo.mp4","--headless"])
    assert args.counter=="dtw" and args.source.name=="demo.mp4"
    assert args.reference_dir.name=="mmfit"
