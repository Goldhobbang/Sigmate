"""Dataset-independent kinematic test input, not captured human pose data."""
import numpy as np
def sequence(exercise,kind='base'):
 out=[]
 for t in range(48):
  depth=(1-np.cos(t*2*np.pi/47))/2
  if exercise=='squat':
   dy=.16*depth
   p=np.array([[.5,.13+dy],[.48,.12+dy],[.52,.12+dy],[.46,.14+dy],[.54,.14+dy],
    [.35,.30+dy],[.65,.30+dy],[.30,.43+dy],[.70,.43+dy],[.28,.56+dy],[.72,.56+dy],
    [.43,.55+dy],[.57,.55+dy],[.40,.77],[.60,.77],[.38,.95],[.62,.95]],float)
  else:
   dy=.14*depth
   p=np.array([[.17,.33+dy],[.16,.32+dy],[.18,.32+dy],[.15,.34+dy],[.19,.34+dy],
    [.25,.40+dy],[.27,.40+dy],[.27,.57],[.29,.57],[.18,.68],[.20,.68],
    [.55,.43+.08*depth],[.57,.43+.08*depth],[.73,.46],[.75,.46],[.88,.46],[.90,.46]],float)
  if kind=='joint_shift' and 8<=t<23:p[14,1]+=.35;p[8,0]-=.20
  if kind=='short_gap' and 10<=t<13:p[[5,6,11,12]]=np.nan
  out.append(p)
 return np.asarray(out)
def fixtures(bundle):
 from .model import DeviationPredictor
 return [dict(profile=profile,exercise=views['all']['exercise'],kind=kind,
   source='dataset-independent hand-defined kinematics v1',
   expected=DeviationPredictor(bundle,profile).predict(sequence(views['all']['exercise'],kind),views['all']['exercise']))
  for profile,views in bundle['profiles'].items() for kind in ['base','joint_shift','short_gap']]
