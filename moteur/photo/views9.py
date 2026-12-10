"""Nine production/diagnostic cameras. Legacy 20-camera checkpoints remain readable."""
import torch
from cs_models import camera_features,VIEWS
from cs_v4_models import VIEWS20
from cs_angle_labels import VIEWS as LABEL_VIEWS
VIEWS9=((0,0),(45,20),(90,0),(135,20),(180,0),(225,20),(270,0),(315,20),(0,90))
INDICES9=tuple(VIEWS.index(v) for v in VIEWS9)
MIRROR9=(0,7,6,5,4,3,2,1,8)
def cameras9(device):
    return torch.stack([camera_features(*v) for v in VIEWS9]).to(device)
def label_camera(index,device):
    return camera_features(*LABEL_VIEWS[index]).to(device)
def reflect_pose(pose):
    # Reflection across the longitudinal plane: azimuth changes sign.
    result=pose.clone();result[...,0]=-result[...,0];return result
def nearest9(pose):
    a,e=pose
    if e>=70:return 8
    return min(range(8),key=lambda i:(min((VIEWS9[i][0]-a)%360,(a-VIEWS9[i][0])%360),abs(VIEWS9[i][1]-e)))
def mirrored_label(index):
    a,e=LABEL_VIEWS[index]
    return LABEL_VIEWS.index(((360-a)%360,e))
