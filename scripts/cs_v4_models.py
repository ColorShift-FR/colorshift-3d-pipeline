"""ColorShift V4: ordered camera-labelled or unknown-view reference fusion.
Own randomly initialized model, with shared identity latent and fixed target angles.
"""
import torch
from torch import nn
import torch.nn.functional as F
from cs_models import camera_features
from cs_v3_models import PhotoV3,MeshV3,Encoder,SIZE,VIEWS20,INDICES,cameras,photo_loss
VERSION=4
PRIMARY=((0,0),(180,0),(90,0),(270,0))
MAX_REFS=8
def pose_features(pose,primary=True):
    # Unknown input pose is explicitly distinguished from any real azimuth.
    camera=torch.zeros(4) if pose is None else camera_features(*pose)
    return torch.cat([camera,torch.tensor([float(pose is not None),float(primary)])])
class PhotoV4(PhotoV3):
    def __init__(self):
        super().__init__()
        self.pose_embed=nn.Sequential(nn.Linear(6,64),nn.SiLU(),nn.Linear(64,256))
        self.ref_score=nn.Sequential(nn.Linear(256,64),nn.SiLU(),nn.Linear(64,1))
        self.fuse=nn.Sequential(nn.Linear(768,512),nn.SiLU(),nn.Linear(512,256))
    def encode(self,refs,refposes=None):
        if refs.ndim!=5 or not 1<=refs.shape[1]<=MAX_REFS or refs.shape[2]!=3:raise ValueError('1 to 8 RGB reference images required')
        b,n,c,h,w=refs.shape
        if refposes is None:
            refposes=torch.zeros((b,n,6),device=refs.device,dtype=refs.dtype)
            refposes[:,:,5]=1
        if refposes.shape!=(b,n,6):raise ValueError('Reference pose layout')
        z=self.encoder(refs.reshape(b*n,c,h,w)).reshape(b,n,256)
        z=z+self.pose_embed(refposes)
        primary=refposes[:,:,5]>0.5
        if not bool(primary.any(1).all()):raise ValueError('At least one primary reference required')
        # Primary inputs have priority. Auxiliary references never dominate fusion.
        attention=self.ref_score(z).squeeze(-1).masked_fill(~primary,-1e4).softmax(1)
        main=(z*attention[:,:,None]).sum(1)
        maximum=z.masked_fill(~primary[:,:,None],-1e4).max(1).values
        aux=~primary
        supplemental=(z*aux[:,:,None]).sum(1)/aux.sum(1,keepdim=True).clamp_min(1)
        return self.fuse(torch.cat([main,maximum,.25*supplemental],1))
    def forward(self,refs,poses,refposes=None):
        return self.decode(self.encode(refs,refposes),poses)
@torch.no_grad()
def all_views(model,refs,refposes=None,chunk=2):
    latent=model.encode(refs,refposes)
    poses=cameras(refs.device)[None].expand(len(refs),-1,-1)
    return torch.cat([model.decode(latent,poses[:,i:i+chunk]) for i in range(0,20,chunk)],1)
