"""ColorShift Photo V5: spatial reference features and explicit target-camera decoder.
All trainable parameters are initialized locally, without pretrained generators.
"""
import torch
from torch import nn
import torch.nn.functional as F
from cs_models import ConditionalBlock
from cs_v4_models import cameras,VIEWS20,PRIMARY,pose_features,MAX_REFS
from photo.refine_2k import RefineStage,render_2k
from photo.views9 import cameras9,reflect_pose
from photo.spatial_volume import SpatialVolume
from shared.expert import PhotoExpert
from photo.appearance_transfer import AppearanceTransfer
VERSION=6
SIZE=256
class PhotoV5(nn.Module):
    def __init__(self,expert=False):
        super().__init__()
        self.expert=PhotoExpert() if expert else None
        self.appearance_transfer=AppearanceTransfer() if expert else None
        # Native 512 output from learned 128px features, not a 256px RGBA resize.
        self.native_head=nn.Sequential(nn.Conv2d(16,96,3,padding=1),nn.PixelShuffle(2),nn.GroupNorm(6,24),nn.SiLU(),nn.Conv2d(24,64,3,padding=1),nn.PixelShuffle(2),nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,4,3,padding=1)) if expert else None
        self.teacher_heads=nn.ModuleDict({'features':nn.Conv2d(64,384,1),'depth':nn.Conv2d(64,1,1)}) if expert else None
        self.view_embed=nn.Embedding(20,32)
        self.view_cond=nn.Linear(32,128,bias=False)
        self.view_seed=nn.Linear(32,32*8*8,bias=False)
        nn.init.zeros_(self.view_cond.weight);nn.init.zeros_(self.view_seed.weight)
        self.hr_stages=nn.ModuleList([RefineStage() for _ in range(3)])
        self.register_buffer('hr_steps',torch.zeros(3,dtype=torch.long))
        self.register_buffer('joint_hr_steps',torch.zeros(3,dtype=torch.long))
        self.encoder=nn.Sequential(nn.Conv2d(3,24,5,2,2),nn.GroupNorm(8,24),nn.SiLU(),
            nn.Conv2d(24,48,3,2,1),nn.GroupNorm(8,48),nn.SiLU(),
            nn.Conv2d(48,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU())
        # Parallel high-resolution encoder retains native reference detail.
        self.detail_encoder=nn.Sequential(nn.Conv2d(3,32,5,4,2),nn.GroupNorm(8,32),nn.SiLU(),nn.Conv2d(32,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,96,3,2,1),nn.GroupNorm(8,96),nn.SiLU(),nn.Conv2d(96,128,3,padding=1),nn.SiLU(),nn.Conv2d(128,64,3,padding=1))
        nn.init.zeros_(self.detail_encoder[-1].weight);nn.init.zeros_(self.detail_encoder[-1].bias)
        self.capacity_decoder=nn.Sequential(nn.Conv2d(64,128,3,padding=1),nn.GroupNorm(8,128),nn.SiLU(),nn.Conv2d(128,128,3,padding=1),nn.GroupNorm(8,128),nn.SiLU(),nn.Conv2d(128,64,3,padding=1))
        nn.init.zeros_(self.capacity_decoder[-1].weight);nn.init.zeros_(self.capacity_decoder[-1].bias)
        # Spatial pooling retains front/rear and left/right evidence.
        self.angle_head=nn.Sequential(nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(64*16,128),nn.SiLU(),nn.Linear(128,20))
        self.top_angle_head=nn.Linear(128,1)
        self.top_embed=nn.Parameter(torch.zeros(32))
        self.geometry=SpatialVolume()
        self.geometry_mix=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,64,3,padding=1))
        # Real images with unknown poses train an independent appearance head,
        # not a randomly selected novel-view camera.
        self.observed_head=nn.Sequential(nn.Conv2d(64,128,3,padding=1),nn.PixelShuffle(2),nn.SiLU(),
            nn.Conv2d(32,96,3,padding=1),nn.PixelShuffle(2),nn.SiLU(),
            nn.Conv2d(24,64,3,padding=1),nn.PixelShuffle(2),nn.SiLU(),nn.Conv2d(16,4,3,padding=1))
        self.keys=nn.Linear(64+6,64)
        self.query=nn.Sequential(nn.Linear(4,64),nn.SiLU(),nn.Linear(64,64))
        self.cond=nn.Sequential(nn.Linear(64+4,128),nn.SiLU(),nn.Linear(128,128))
        self.camera_seed=nn.Linear(4,32*8*8)
        self.spatial=nn.Conv2d(64,64,3,padding=1)
        self.mid=ConditionalBlock(96,64)
        self.up=nn.ModuleList([ConditionalBlock(64,48),ConditionalBlock(48,24),ConditionalBlock(24,16)])
        self.out=nn.Conv2d(16,4,3,padding=1)
        self.refine=nn.Sequential(nn.Conv2d(20,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,4,3,padding=1))
    def encode_maps(self,images):
        low=self.encoder(F.interpolate(images,size=(256,256),mode='bilinear',align_corners=False,antialias=True))
        high=self.detail_encoder(F.interpolate(images,size=(512,512),mode='bilinear',align_corners=False,antialias=True))
        maps=low+high
        return self.expert(maps) if self.expert is not None else maps
    def reconstruct_observed(self,images,resolution=256):
        features=self.encode_maps(images)
        # Real photos without pose labels also teach the shared pixel decoder.
        # A separate observed task supplies spatial evidence, not camera targets.
        raw_observed=self.observed_head(features)
        n=features.shape[0]
        neutral=features.new_zeros((n,128))
        seed=features.new_zeros((n,32,8,8))
        layout=features+self.capacity_decoder(features)
        if self.appearance_transfer is not None:layout=layout+self.appearance_transfer(layout[:,None],features[:,None])[:,0]
        shared=self.decode_pixels(layout,seed,neutral,resolution)
        raw_observed=F.interpolate(raw_observed,size=(resolution,resolution),mode='bilinear',align_corners=False)
        raw=.2*raw_observed+.8*shared;alpha=raw[:,3:4].sigmoid()
        return torch.cat([raw[:,:3].sigmoid()*alpha,alpha],1)*2-1
    def classify_angle(self,images):
        if images.ndim!=4 or images.shape[1]!=3:raise ValueError('RGB images required')
        features=self.encode_maps(images)
        hidden=self.angle_head[:-1](features)
        return torch.cat([self.angle_head[-1](hidden),self.top_angle_head(hidden)],-1)
    def load_compatible(self,weights):
        missing,unexpected=self.load_state_dict(weights,strict=False)
        head_keys={k for k in self.state_dict() if k.startswith('angle_head.')}
        new_keys={k for k in self.state_dict() if k.startswith('top_')}
        geometry_keys={k for k in self.state_dict() if k.startswith(('geometry.','geometry_mix.'))}
        observed_keys={k for k in self.state_dict() if k.startswith('observed_head.')}
        expansion={k for k in self.state_dict() if k=='joint_hr_steps' or k.startswith(('detail_encoder.','capacity_decoder.','geometry.detail.')) or (k.startswith('hr_stages.') and '.capacity.' in k)}
        allowed=[a|b|c|d for a in (set(),head_keys,new_keys,head_keys|new_keys) for b in (set(),geometry_keys) for c in (set(),observed_keys) for d in (set(),expansion)]
        expert_keys={k for k in self.state_dict() if k.startswith(('expert.','teacher_heads.'))}
        allowed=allowed+[a|expert_keys for a in allowed]
        native_keys={k for k in self.state_dict() if k.startswith('native_head.')}
        allowed=allowed+[a|native_keys for a in allowed]
        transfer_keys={k for k in self.state_dict() if k.startswith('appearance_transfer.')}
        allowed=allowed+[a|transfer_keys for a in allowed]
        if unexpected or set(missing) not in allowed:raise ValueError('Incompatible Photo V6 checkpoint')
        return bool(missing)
    def encode(self,refs,refposes):
        if refs.ndim!=5 or not 1<=refs.shape[1]<=MAX_REFS or refs.shape[2]!=3:raise ValueError('1 to 5 RGB references required')
        b,n=refs.shape[:2]
        if refposes.shape!=(b,n,6):raise ValueError('Invalid reference pose layout')
        maps=self.encode_maps(refs.flatten(0,1)).reshape(b,n,64,32,32)
        keys=self.keys(torch.cat([maps.mean((-1,-2)),refposes],-1))
        return maps,keys,refposes,self.geometry(maps)
    def decode(self,state,poses,resolution=256):
        maps,keys,rp,volume=state;b,n=poses.shape[:2]
        if resolution not in ((128,256,512) if self.native_head is not None else (128,256)) or poses.shape!=(b,n,4):raise ValueError('Camera layout')
        q=self.query(poses)
        logits=torch.einsum('bvc,brc->bvr',q,keys)/8+rp[:,None,:,5]*.7
        # Known input poses favor spatial information from nearby views.
        logits=logits+2*torch.einsum('bvc,brc->bvr',poses,rp[:,:,:4])*rp[:,None,:,4]
        weights=logits.softmax(-1)
        x=torch.einsum('bvr,brchw->bvchw',weights,maps).flatten(0,1)
        flat=poses.flatten(0,1)
        ids=(flat[:,None]-cameras(flat.device)[None]).square().sum(-1).argmin(-1)
        vid=self.view_embed(ids)+self.top_embed[None]*(flat[:,2:3]>.95).to(flat.dtype)
        c=self.cond(torch.cat([x.mean((-1,-2)),flat],1))+self.view_cond(vid)
        seed=(self.camera_seed(flat)+self.view_seed(vid)).reshape(b*n,32,8,8)
        # Explicit pose injection is not dependent on the global identity vector.
        # Preserve spatial reference features that the 16px bottleneck would discard.
        # The skip is camera-attention weighted; it is not a pasted input image.
        # Distant or unknown input cameras must not dominate the target's pixel layout.
        similarity=torch.einsum('bvc,brc->bvr',poses[:,:,:2],rp[:,:,:2])
        elevation=torch.einsum('bvc,brc->bvr',poses[:,:,2:4],rp[:,:,2:4])
        nearby=(weights*rp[:,None,:,4]*((similarity+1)/2).clamp(0,1).pow(4)*elevation.clamp(0,1).pow(4)).sum(-1).flatten()[:,None,None,None]
        spatial_weight=.10+.65*nearby
        x=x*spatial_weight+x.mean((-1,-2),keepdim=True)*(1-spatial_weight)
        projected,coverage=self.geometry.project(volume,poses)
        # The requested camera determines the spatial layout. Reference pixels
        # supply appearance, with stronger transfer only for nearby cameras.
        x=.30*x+.70*self.geometry_mix(projected)
        x=x+self.capacity_decoder(x)
        if self.appearance_transfer is not None:
            x=x+self.appearance_transfer(x.reshape(b,n,64,32,32),maps).flatten(0,1)
        raw=self.decode_pixels(x,seed,c,resolution)
        # A soft logit prior cannot permanently forbid a pixel where the
        # coarse volume missed a surface. Silhouette losses can repair it.
        geom=F.interpolate(coverage.flatten(0,1),size=raw.shape[-2:],mode='bilinear',align_corners=False)
        prior=torch.logit(geom.clamp(.05,.95))
        a=(raw[:,3:4]+.6*prior).sigmoid()
        return (torch.cat([raw[:,:3].sigmoid()*a,a],1)*2-1).reshape(b,n,4,resolution,resolution)
    def decode_pixels(self,x,seed,c,resolution):
        low=F.avg_pool2d(x,2)
        detail=x-F.interpolate(low,size=(32,32),mode='bilinear',align_corners=False)
        x=self.mid(torch.cat([self.spatial(low),F.interpolate(seed,size=(16,16),mode='bilinear',align_corners=False)],1),c)
        for i,block in enumerate(self.up):
            x=F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)
            if i==0:x=x+.25*detail
            x=block(x,c)
        raw=self.out(x)
        native=self.native_head(x) if resolution==512 and self.native_head is not None else None
        if resolution>=256:
            x=F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)
            raw=F.interpolate(raw,scale_factor=2,mode='bilinear',align_corners=False)
            raw=raw+self.refine(torch.cat([x,raw],1))
        if native is not None:
            raw=F.interpolate(raw,size=(512,512),mode='bilinear',align_corners=False)+native
        return raw
    def prepare_views(self,refs,refposes):
        return self.encode(refs,refposes),self.encode(refs.flip(-1),reflect_pose(refposes))
    def decode_prepared(self,states,poses,resolution=256):
        direct,mirrored=states
        right=poses[...,0]<-1e-5
        if not bool(right.any()):return self.decode(direct,poses,resolution)
        if bool(right.all()):return self.decode(mirrored,reflect_pose(poses),resolution).flip(-1)
        if bool((right==right[:1]).all()):
            # Decode each camera exactly once, restoring requested order.
            left_ids=torch.where(~right[0])[0];right_ids=torch.where(right[0])[0]
            a=self.decode(direct,poses[:,left_ids],resolution)
            b=self.decode(mirrored,reflect_pose(poses[:,right_ids]),resolution).flip(-1)
            order=torch.cat((left_ids,right_ids)).argsort()
            return torch.cat((a,b),1)[:,order]
        a=self.decode(direct,poses,resolution)
        b=self.decode(mirrored,reflect_pose(poses),resolution).flip(-1)
        return torch.where(right[...,None,None,None],b,a)
    def geometry_from_states(self,states,occupancy):
        maps,_,_,volume=states[0]
        reflected,_,_,mirror_volume=states[1]
        direct=self.geometry.occupancy_loss(maps,occupancy,volume)
        return .5*(direct+self.geometry.occupancy_loss(reflected,occupancy.flip(2),mirror_volume))
    def geometry_loss(self,refs,refposes,occupancy):
        return self.geometry_from_states(self.prepare_views(refs,refposes),occupancy)
    def forward_with_geometry(self,refs,poses,refposes,occupancy,resolution=256):
        states=self.prepare_views(refs,refposes)
        return self.decode_prepared(states,poses,resolution),self.geometry_from_states(states,occupancy)
    def forward(self,refs,poses,refposes,resolution=256):
        right=poses[...,0]<-1e-5
        if not bool(right.any()):return self.decode(self.encode(refs,refposes),poses,resolution)
        if bool(right.all()):return self.decode(self.encode(refs.flip(-1),reflect_pose(refposes)),reflect_pose(poses),resolution).flip(-1)
        return self.decode_prepared(self.prepare_views(refs,refposes),poses,resolution)
@torch.no_grad()
def all_views(model,refs,refposes,chunk=2,resolution=256):
    state=model.encode(refs,refposes);poses=cameras(refs.device)[None].expand(len(refs),-1,-1)
    return torch.cat([model.decode(state,poses[:,i:i+chunk],resolution) for i in range(0,20,chunk)],1)

@torch.no_grad()
def iter_2k(model,refs,refposes):
    if len(refs)!=1:raise ValueError('2K generation requires one vehicle at a time')
    state=model.encode(refs,refposes);poses=cameras(refs.device)
    for i in range(20):
        pose=poses[i:i+1]
        base=model.decode(state,pose[None],256)[:,0]
        yield i,render_2k(model,base,pose),base[0].float().cpu()

@torch.no_grad()
def all_views9(model,refs,refposes,chunk=2,resolution=256):
    poses=cameras9(refs.device)[None].expand(len(refs),-1,-1)
    states=model.prepare_views(refs,refposes)
    return torch.cat([model.decode_prepared(states,poses[:,i:i+chunk],resolution) for i in range(0,9,chunk)],1)

@torch.no_grad()
def iter_2k9(model,refs,refposes):
    if len(refs)!=1:raise ValueError('2K generation requires one vehicle at a time')
    poses=cameras9(refs.device);states=model.prepare_views(refs,refposes)
    for i in range(9):
        pose=poses[i:i+1]
        resolution=512 if model.native_head is not None else 256
        base=model.decode_prepared(states,pose[None],resolution)[:,0]
        yield i,render_2k(model,base,pose),base[0].float().cpu()
