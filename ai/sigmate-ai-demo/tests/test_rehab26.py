import pytest
from sigmate_ai.deviation.rehab26 import fold_roles,parse_correctness,balanced_train,view_bucket

def test_five_fold_persons_and_camera_groups_never_leak():
 subjects=["p01","p02","p03","p04","p05"]
 tested=[]
 for i in range(5):
  train,calibration,test=fold_roles(subjects,i)
  assert len(train)==len(calibration)==2 and len(test)==1
  assert not (train&calibration or train&test or calibration&test)
  assert train|calibration|test==set(subjects)
  tested.extend(test)
 assert sorted(tested)==subjects

def test_dataset_specific_labels_do_not_invert_correctness():
 assert parse_correctness("1")==0
 assert parse_correctness("5")==1
 with pytest.raises(ValueError):parse_correctness("0")
 with pytest.raises(ValueError):parse_correctness("good")

def test_template_sampling_excludes_bad_and_other_participants():
 rows=[
  dict(id="normal",subject="p01",view="front",bad=0),
  dict(id="bad",subject="p01",view="front",bad=1),
  dict(id="otherperson",subject="p02",view="front",bad=0),
 ]
 assert [r["id"] for r in balanced_train(rows,{"p01"},"all")]==["normal"]
 assert view_bucket(-90)=="side"
 assert view_bucket(0)=="front"
 assert view_bucket(45)=="diagonal"
