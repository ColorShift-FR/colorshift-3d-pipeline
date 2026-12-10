import sys,tempfile,unittest,random
from pathlib import Path
from unittest.mock import patch
ENGINE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ENGINE/'scripts'),str(ENGINE)]
import numpy as np
import torch
from torch import nn
from photo.network_v5 import PhotoV5
from model3d.network import MeshV3
from cs_optim_state import pack_optim,restore_optim
from cs_teacher_cache import read_targets,distill
from cs_mesh_curriculum import GRID,photo_exercise,points
from cs_synthetic import geometry,render

class V13Tests(unittest.TestCase):
    def test_expanded_parameter_counts(self):
        with torch.device('meta'):
            photo=PhotoV5(expert=True)
            mesh=MeshV3(view_count=9,expert=True)
        p=sum(x.numel() for x in photo.parameters())
        m=sum(x.numel() for x in mesh.parameters())
        print(f'V13 trainable parameters Photo={p:,} Mesh={m:,}',flush=True)
        self.assertGreaterEqual(p,58000000)
        self.assertLess(p,75000000)
        self.assertGreaterEqual(m,30000000)
        self.assertLess(m,40000000)
    def test_photo_expansion_preserves_initial_features_and_learns(self):
        torch.set_num_threads(2)
        old=PhotoV5().eval()
        new=PhotoV5(expert=True).eval()
        self.assertTrue(new.load_compatible(old.state_dict()))
        x=torch.randn(1,3,128,128)
        with torch.no_grad():self.assertTrue(torch.equal(old.encode_maps(x),new.encode_maps(x)))
        new.train()
        maps=new.encode_maps(x)
        maps.square().mean().backward()
        self.assertGreater(float(new.expert.tokens.out_proj.weight.grad.abs().sum()),0)
    def test_geometry_coordinate_query_and_teacher_head(self):
        torch.set_num_threads(2)
        m=MeshV3(view_count=9,expert=True)
        views=torch.randn(1,9,4,64,64)
        latent=m.encode_volume(views)
        coarse=m.decoder(latent)[:,0]
        xyz=torch.rand(1,64,3)*2-1
        z=m.query(latent,coarse,xyz)
        self.assertEqual(z.shape,(1,64))
        self.assertTrue(torch.isfinite(z).all())
        z.square().mean().backward()
        self.assertIsNotNone(m.fine[-1].weight.grad)
        m.zero_grad(set_to_none=True)
        loss=m.teacher_loss(views[:,0],torch.rand(1,384,16,16),torch.rand(1,1,64,64),torch.ones(1,1,64,64))
        loss.backward()
        self.assertGreater(float(m.teacher_depth.weight.grad.abs().sum()),0)
        self.assertIsNone(m.fine[-1].weight.grad)
    def test_cached_teacher_supervision_train_only(self):
        class Student(nn.Module):
            def __init__(self):
                super().__init__()
                self.encode_maps=nn.Conv2d(3,64,3,padding=1,stride=16)
                self.teacher_heads=nn.ModuleDict({'features':nn.Conv2d(64,384,1),'depth':nn.Conv2d(64,1,1)})
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);row={'weak_mask_sha256':'a'*64,'split':'train'}
            np.savez_compressed(root/('a'*64+'.npz'),features=np.ones((384,16,16),np.float16),depth=np.ones((1,64,64),np.float16)*.5)
            t=read_targets(row,root)
            self.assertIsNotNone(t)
            self.assertIsNone(read_targets({'weak_mask_sha256':'../bad'},root))
            model=Student()
            image=torch.ones(4,64,64)*.5
            with patch('cs_teacher_cache.read_targets',return_value=t):
                loss=distill(model,row,image,'cpu')
                self.assertIsNotNone(loss)
                loss.backward()
                self.assertGreater(float(model.teacher_heads['features'].weight.grad.abs().sum()),0)
                self.assertIsNone(distill(model,{**row,'split':'validation'},image,'cpu'))
    def test_native_128_truth_is_not_resized_32(self):
        a=geometry('berline',100001,grid_size=32,rich=True)>0
        b=geometry('berline',100001,grid_size=128,rich=True)>0
        self.assertEqual(b.shape,(128,128,128))
        self.assertTrue(np.any(b!=a.repeat(4,0).repeat(4,1).repeat(4,2)))
        self.assertEqual(render(b.astype(np.uint8),0,90,size=128).size,(128,128))
        xyz,target=points(b,42,'cpu')
        self.assertEqual(xyz.shape[-1],3)
        idx=((xyz[0].numpy()+1)*.5*(GRID-1)).round().astype(int)
        self.assertTrue(np.array_equal(target[0].numpy(),b[tuple(idx.T)].astype(np.float32)))
    def test_rich_photo_exercises_exclude_target_cameras(self):
        images=np.zeros((9,128,128,4),np.uint8)
        images[...,3]=255
        vox=np.zeros((128,128,128),bool);vox[20:100,48:80,40:90]=True
        with patch('cs_mesh_curriculum.sample',return_value=(images,vox)):
            refs,poses,cam,target,occupancy=photo_exercise(Path('.'),0,random.Random(1),'cpu')
        self.assertEqual(cam.shape,(1,3,4))
        self.assertEqual(occupancy.shape,(1,128,128,128))
        for p in poses[0]:self.assertFalse(torch.isclose(cam[0],p[:4]).all(-1).any())
    def test_optimizer_expansion_by_name(self):
        old=nn.Sequential()
        old.add_module('old',nn.Linear(3,2))
        opt=torch.optim.AdamW(old.parameters(),lr=1e-4)
        old(torch.ones(1,3)).sum().backward();opt.step()
        payload=pack_optim(old,opt)
        class Bigger(nn.Module):
            def __init__(self):
                super().__init__()
                self.extra=nn.Linear(3,3)
                self.old=nn.Linear(3,2)
        new=Bigger();new.old.load_state_dict(old.old.state_dict())
        fresh=torch.optim.AdamW(new.parameters(),lr=1e-4)
        self.assertTrue(restore_optim(new,fresh,payload,allow_expansion=True))
        self.assertTrue(torch.equal(fresh.state[new.old.weight]['exp_avg'],opt.state[old.old.weight]['exp_avg']))
        self.assertNotIn(new.extra.weight,fresh.state)
