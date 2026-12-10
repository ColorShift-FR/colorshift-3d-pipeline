import sys,unittest,random,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from cs_v4_models import cameras,pose_features
from photo.network_v5 import PhotoV5,all_views
from photo.losses_v5 import appearance,angle_loss,view_quality,target_quality,pose_accuracy
from photo.data_v5 import exercises,reference
from cs_v5_train import ready,METRICS_VERSION
class PhotoV5Tests(unittest.TestCase):
    def photo_rows(self,count,split='train',author='Photographe A',color=(185,20,20,255),title='Berline'):
        from PIL import Image
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        rows=[]
        for i in range(count):
            path=Path(tmp.name)/f'{i}.png';Image.new('RGBA',(64,64),color).save(path)
            rows.append(dict(group='a/b/v1',split=split,sha256=str(path),path=str(path),target=str(path),author=author,title=title))
        return rows
    def test_native_forward_backward_and_pose(self):
        torch.set_num_threads(2);torch.manual_seed(4)
        m=PhotoV5();r=torch.rand(1,2,3,256,256)*2-1
        p=torch.stack([pose_features((0,0)),pose_features((180,0))])[None]
        pred=m(r,cameras('cpu')[None,:2],p)[0]
        self.assertEqual(pred.shape,(2,4,256,256))
        t=torch.zeros(2,4,128,128);t[:,3]=1
        l=appearance(pred,t)+angle_loss(pred,t);l.backward()
        self.assertTrue(torch.isfinite(l))
        self.assertGreater(float(m.camera_seed.weight.grad.abs().sum()),0)
        self.assertFalse(torch.allclose(pred[0],pred[1]))
        with torch.no_grad():self.assertEqual(all_views(m,r,p,resolution=128).shape,(1,20,4,128,128))
    def test_collapsed_views_rejected(self):
        v=torch.full((20,4,128,128),-1.);v[:,:,30:90,20:108]=.6
        self.assertFalse(view_quality(v)['passed'])
        self.assertFalse(ready(dict(heldout_groups=2,heldout_loss=.2,passed_fraction=1,diversity=.001,detail=.08)))
    def test_excluded_target_and_split(self):
        rows=self.photo_rows(7)+self.photo_rows(1,'validation')
        ex=exercises(rows,'train',42)
        self.assertTrue(ex)
        for refs,target,held in ex:
            self.assertTrue(held);self.assertLessEqual(len(refs),5)
            self.assertTrue(all(x['sha256']!=target['sha256'] and x['split']==target['split'] for x in refs))
        self.assertEqual(exercises(rows,'validation',42),[])
    def test_reference_composite(self):
        x=torch.full((4,2,2),-1.)
        self.assertTrue(torch.equal(reference(x),torch.zeros(3,2,2)))
    def test_texture_and_real_validation(self):
        target=torch.full((1,4,64,64),-1.)
        target[:,3,12:52,8:56]=1.
        target[:,:3,12:52,8:56]=0.
        target[:,:3,12:52,8:56:2]=.8
        flat=target.clone();flat[:,:3,12:52,8:56]=.4
        self.assertGreater(float(appearance(flat,target)),float(appearance(target,target)))
        self.assertAlmostEqual(target_quality(target,target)['iou'],1.)
        self.assertLess(target_quality(flat,target)['texture_ratio'],.1)
        m=dict(metrics_version=METRICS_VERSION,heldout_groups=2,heldout_loss=.2,
               passed_fraction=1.,intact_gallery_fraction=1.,diversity=.08,detail=.04,iou=.8,rgb_error=.1,
               texture_ratio=1.,lpips=.2,dino=.85,pose_count=6,pose_accuracy=.9,
               observed_detail_error=.2,observed_detail_count=3,novel_detail_error=.35,novel_detail_count=3,
               sharpness_error=.2,structure_error=.25,blob_score=.1,
               real_angle_count=4,real_angle_groups=2,real_angle_accuracy=.8,
               gallery_iou=.8,top_iou=.75,gallery_order=.9,
               hr_2k_steps=30,joint_hr_2k_steps=25,hr_val_count=3,hr_val_groups=2,hr_loss=.1,hr_baseline=.2)
        self.assertTrue(ready(m))
        for key,value in [('lpips',None),('dino',.5),('iou',.5),('texture_ratio',.1),('observed_detail_error',.7),('observed_detail_count',0),('novel_detail_error',.8),('novel_detail_count',0),('sharpness_error',.5),('structure_error',.6),('blob_score',.6),('metrics_version',1),('pose_accuracy',.1),('gallery_order',.1),('intact_gallery_fraction',.5),('top_iou',.1),('real_angle_accuracy',.1),('real_angle_count',0),('hr_2k_steps',0),('joint_hr_2k_steps',0),('hr_loss',.3)]:
            self.assertFalse(ready({**m,key:value}))
    def test_two_references_for_heldout(self):
        rows=self.photo_rows(2,'validation')
        self.assertEqual(exercises(rows,'validation',42),[])
        rows.extend(self.photo_rows(1,'validation'))
        self.assertTrue(exercises(rows,'validation',42))
        for refs,target,held in exercises(rows,'validation',42):
            self.assertTrue(held)
            self.assertGreaterEqual(len(refs),2)
            self.assertNotIn(target['sha256'],[r['sha256'] for r in refs])
    def test_mask_excludes_background(self):
        import numpy as np
        from PIL import Image
        from cs_vehicle_mask import prepare_mask
        rgb=np.full((100,160,3),255,np.uint8)
        mask=np.zeros((100,160),np.float32)
        mask[35:65,25:135]=1
        mask[22:35,55:105]=1
        rgb[mask>0]=[30,60,90]
        rgb[70:80,40:110]=[255,0,0]
        result,quality=prepare_mask(Image.fromarray(rgb),mask,(25/160,22/100,135/160,65/100))
        arr=np.array(result)
        self.assertEqual(quality['mask_method'],'MASKRCNN_COCO_HR_V1')
        self.assertFalse(((arr[:,:,0]>200)&(arr[:,:,1]<20)&(arr[:,:,3]>128)).any())
    def test_ordered_camera_loss(self):
        target=torch.full((2,4,64,64),-1.)
        target[0,:,16:48,8:24]=.8
        target[1,:,16:48,40:56]=.8
        self.assertTrue(pose_accuracy(target,target))
        self.assertFalse(pose_accuracy(target.flip(0),target))
        self.assertGreater(float(angle_loss(target.flip(0),target)),float(angle_loss(target,target)))
        collapsed=target[:1].expand_as(target)
        self.assertGreater(float(angle_loss(collapsed,target)),float(angle_loss(target,target)))
    def test_native_hr_training_and_render(self):
        from photo.refine_2k import patch_loss,render_2k
        torch.set_num_threads(2)
        model=PhotoV5()
        base=torch.zeros(1,4,256,256);base[:,3]=.8
        target=torch.zeros(4,2048,2048);target[3]=.8
        target[:3,::2]=.2
        pose=cameras('cpu')[:1]
        base.requires_grad_(True)
        loss,level=patch_loss(model,base,pose,target,random.Random(11),joint=True,patches=1,full_512=True)
        self.assertEqual(level,3)
        loss.backward()
        self.assertGreater(float(model.hr_stages[2].net[-1].weight.grad.abs().sum()),0)
        self.assertGreater(float(model.hr_stages[2].capacity[-1].weight.grad.abs().sum()),0)
        self.assertGreater(float(base.grad.abs().sum()),0)
        self.assertEqual(patch_loss(model,base,pose,target[:,:256,:256],random.Random(11))[1],0)
        result=render_2k(model,base,pose,tile=64)
        self.assertEqual(result.shape,(4,2048,2048))
        self.assertTrue(torch.isfinite(result).all())
    def test_incompatible_same_generation_not_mixed(self):
        from cs_reference_identity import compatible,coherent_groups
        sedan=self.photo_rows(3)
        highroof=self.photo_rows(2,author='Photographe B',color=(225,225,225,255),title='Ambulance')
        other_paint=self.photo_rows(1,color=(15,35,210,255))
        other_style=self.photo_rows(1,title='Ambulance')
        self.assertTrue(compatible(sedan[0],sedan[1]))
        self.assertFalse(compatible(sedan[0],highroof[0]))
        self.assertFalse(compatible(sedan[0],other_paint[0]))
        self.assertFalse(compatible(sedan[0],other_style[0]))
        rows=highroof+other_paint+other_style+sedan
        out=exercises(rows,'train',42)
        self.assertTrue(out)
        for refs,target,held in out:
            self.assertTrue(held)
            self.assertEqual(len(refs),2)
            self.assertIn(target,sedan)
            self.assertTrue(all(r in sedan for r in refs))
        self.assertEqual(coherent_groups(highroof+other_paint+other_style),set())
        self.assertEqual(coherent_groups(rows),{'a/b/v1'})
    def test_collection_backoff_independent_of_training_pause(self):
        from cs_v5_train import collection_retry_delay
        self.assertEqual(collection_retry_delay('COLLECTING',{},100),0)
        self.assertEqual(collection_retry_delay('TIME_BUDGET',{},100),0)
        self.assertEqual(collection_retry_delay('OFFLINE',{},100),600)
        self.assertEqual(collection_retry_delay('COLLECTION_ERROR',{},100),600)
        self.assertEqual(collection_retry_delay('RATE_LIMITED',{'retry_after':1900},100),1801)
        self.assertEqual(collection_retry_delay('CACHE_FULL',{},100),1800)
    def test_preview_choice_does_not_change_validation_set(self):
        from cs_preview_choice import choose_preview
        a=self.photo_rows(3,'validation')
        b=[{**r,'group':'renault/clio'} for r in self.photo_rows(3,'train')]
        val=exercises(a,'validation',42)
        before=list(val)
        ex,result=choose_preview(a+b,val,[],{'mode':'group','id':'request1','group':'renault/clio'},{},101)
        self.assertEqual(ex[1]['group'],'renault/clio')
        self.assertTrue(all(r['group']=='renault/clio' for r in ex[0]))
        self.assertEqual(result['state'],'applied')
        self.assertEqual(val,before)
        ex2,result2=choose_preview(a+b,val,[],{'mode':'next','id':'request2'},result,102)
        self.assertNotEqual(result2['group'],result['group'])
        ex3,result3=choose_preview(a+b,val,[],{'mode':'next','id':'request2'},result2,103)
        self.assertEqual(result3['group'],result2['group'])
        self.assertEqual(choose_preview(a+b,val,[],{'mode':'group','id':'request3','group':'unknown'},result3,104)[1]['state'],'unavailable')
    def test_angle_head_migration_and_supervised_ranking(self):
        from photo.losses_v5 import labelled_angle_loss,labelled_angle_accuracy
        from cs_angle_labels import VIEWS
        from cs_v4_models import VIEWS20
        self.assertEqual(VIEWS[:20],tuple(VIEWS20))
        self.assertEqual(VIEWS[20],(0,90))
        torch.set_num_threads(2)
        original=PhotoV5()
        legacy={k:v for k,v in original.state_dict().items() if not k.startswith('angle_head.')}
        model=PhotoV5()
        self.assertTrue(model.load_compatible(legacy))
        self.assertTrue(torch.equal(model.camera_seed.weight,original.camera_seed.weight))
        self.assertTrue(torch.equal(model.hr_steps,original.hr_steps))
        logits=model.classify_angle(torch.rand(2,3,128,128))
        self.assertEqual(tuple(logits.shape),(2,21))
        torch.nn.functional.cross_entropy(logits,torch.tensor([0,3])).backward()
        self.assertGreater(float(model.angle_head[-1].weight.grad.abs().sum()),0)
        t=torch.full((1,4,64,64),-1.);t[:,:,8:48,8:24]=1.
        wrong=torch.full_like(t,-1.);wrong[:,:,8:48,40:56]=1.
        self.assertTrue(labelled_angle_accuracy(t,wrong,t))
        self.assertFalse(labelled_angle_accuracy(t,t,t))
        self.assertGreater(float(labelled_angle_loss(t,t,t)),float(labelled_angle_loss(t,wrong,t)))
    def test_real_reference_pose_uses_manual_annotation(self):
        from photo.data_v5 import real_tensors
        from cs_angle_labels import angle
        rows=self.photo_rows(2)
        rows[0]['angle_index']=0;rows[1]['angle_index']=3
        _,poses,_,_=real_tensors((rows,rows[0],False),'cpu')
        self.assertTrue(torch.equal(poses[0,0],pose_features((0,0),True)))
        self.assertTrue(torch.equal(poses[0,1],pose_features((180,0),True)))
        self.assertIsNone(angle({'angle_index':True}))
    def test_nine_cameras_and_reflected_side(self):
        from photo.views9 import VIEWS9,cameras9,MIRROR9,reflect_pose,mirrored_label
        from photo.network_v5 import all_views9
        from photo.losses_v5 import view_quality9
        from model3d.network import MeshV3
        torch.set_num_threads(2);torch.manual_seed(7)
        model=PhotoV5().eval()
        r=torch.rand(1,2,3,128,128)
        p=torch.stack([pose_features((0,0)),pose_features((90,0))])[None]
        cams=cameras9('cpu')
        self.assertEqual(VIEWS9[-1],(0,90))
        self.assertEqual(len(VIEWS9),9)
        self.assertTrue(torch.allclose(reflect_pose(cams),cams[list(MIRROR9)],atol=1e-6))
        self.assertEqual(mirrored_label(20),20)
        with torch.no_grad():
            a=model(r,cams[6:7][None],p,resolution=128)
            b=model(r.flip(-1),cams[2:3][None],reflect_pose(p),resolution=128).flip(-1)
            self.assertTrue(torch.allclose(a,b,atol=1e-5))
            v=all_views9(model,r,p,resolution=128)
            self.assertEqual(tuple(v.shape),(1,9,4,128,128))
            self.assertEqual(tuple(MeshV3(view_count=9)(v).shape),(1,32,32,32))
        self.assertFalse(view_quality9(v[0,0:1].expand(9,-1,-1,-1))['passed'])
    def test_legacy_checkpoint_adds_only_top_parameters(self):
        m=PhotoV5()
        legacy={k:v for k,v in m.state_dict().items() if not k.startswith('top_')}
        self.assertTrue(PhotoV5().load_compatible(legacy))
    def test_spatial_projection_and_geometry_learning(self):
        from photo.spatial_volume import SpatialVolume
        from photo.views9 import cameras9
        from photo.losses_v5 import calibrated_geometry_loss
        torch.set_num_threads(2)
        module=SpatialVolume()
        # A long, narrow occupancy grid must project differently from the front,
        # the side and the vertical camera.
        vol=torch.zeros(1,17,16,16,16)
        vol[:,16]=-20
        vol[:,16,5:10,6:10,2:14]=20
        _,mask=module.project(vol,cameras9('cpu')[[0,2,8]][None])
        self.assertGreater(float((mask[0,0]-mask[0,1]).abs().mean()),.05)
        self.assertGreater(float((mask[0,1]-mask[0,2]).abs().mean()),.025)
        maps=torch.rand(1,2,64,32,32)
        vox=torch.zeros(1,32,32,32);vox[:,4:28,12:20,10:20]=1.
        loss=module.occupancy_loss(maps,vox)
        loss.backward()
        self.assertGreater(float(module.seed.weight.grad.abs().sum()),0)
        t=torch.full((3,4,64,64),-1.)
        t[0,:,20:44,24:40]=1;t[1,:,20:44,8:56]=1;t[2,:,8:56,24:40]=1
        self.assertLess(float(calibrated_geometry_loss(t,t)),float(calibrated_geometry_loss(t[:1].expand_as(t),t)))
    def test_geometry_checkpoint_migration(self):
        m=PhotoV5()
        old={k:v for k,v in m.state_dict().items() if not k.startswith(('geometry.','geometry_mix.'))}
        new=PhotoV5()
        self.assertTrue(new.load_compatible(old))
        self.assertTrue(torch.equal(m.camera_seed.weight,new.camera_seed.weight))
        self.assertTrue(torch.equal(m.hr_steps,new.hr_steps))
    def test_dark_and_light_cars_not_grouped(self):
        from cs_reference_identity import compatible
        silver=self.photo_rows(2,color=(195,195,195,255))
        black=self.photo_rows(2,color=(48,48,48,255))
        self.assertTrue(compatible(silver[0],silver[1]))
        self.assertFalse(compatible(silver[0],black[0]))
    def test_unknown_real_image_teaches_shared_pixels_not_camera_or_volume(self):
        from cs_v5_train import real_loss
        from cs_angle_labels import weak_angle,training_label
        torch.set_num_threads(2)
        row=self.photo_rows(1,title='BMW 320i')[0]
        self.assertIsNone(training_label(row))
        self.assertEqual(weak_angle({'title':'BMW - vue de face'}),0)
        self.assertIsNone(weak_angle({'title':'BMW front view three quarter'}))
        self.assertIsNone(weak_angle({'title':'BMW side view'}))
        self.assertIsNone(weak_angle({'title':'BMW top view'}))
        model=PhotoV5()
        loss,_,_,_,metrics=real_loss(model,([row],row,False),'cpu',rng=random.Random(1))
        self.assertTrue(metrics['unposed']);self.assertEqual(metrics['hr_level'],0)
        loss.backward()
        self.assertGreater(float(model.observed_head[-1].weight.grad.abs().sum()),0)
        self.assertGreater(float(model.out.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.refine[-1].weight.grad.abs().sum()),0)
        self.assertGreater(float(model.encoder[0].weight.grad.abs().sum()),0)
        self.assertIsNone(model.camera_seed.weight.grad)
        self.assertIsNone(model.geometry.seed.weight.grad)
        self.assertIsNone(model.hr_stages[0].net[0].weight.grad)
    def test_observed_head_legacy_migration(self):
        model=PhotoV5()
        old={k:v for k,v in model.state_dict().items() if not k.startswith('observed_head.')}
        fresh=PhotoV5()
        self.assertTrue(fresh.load_compatible(old))
        self.assertTrue(torch.equal(fresh.hr_steps,model.hr_steps))
    def test_expanded_capacity_and_old_checkpoint(self):
        torch.set_num_threads(2)
        m=PhotoV5()
        def expanded(k):
            return k=='joint_hr_steps' or k.startswith(('detail_encoder.','capacity_decoder.','geometry.detail.')) or (k.startswith('hr_stages.') and '.capacity.' in k)
        old={k:v for k,v in m.state_dict().items() if not expanded(k)}
        fresh=PhotoV5()
        self.assertTrue(fresh.load_compatible(old))
        self.assertTrue(torch.equal(m.camera_seed.weight,fresh.camera_seed.weight))
        self.assertTrue(torch.equal(m.hr_steps,fresh.hr_steps))
        self.assertEqual(fresh.joint_hr_steps.tolist(),[0,0,0])
        maps=fresh.encode_maps(torch.rand(1,3,512,512))
        self.assertEqual(tuple(maps.shape),(1,64,32,32))
        self.assertEqual(tuple(fresh.geometry(maps[:,None]).shape),(1,17,32,32,32))
        maps.square().mean().backward()
        self.assertGreater(float(fresh.detail_encoder[-1].weight.grad.abs().sum()),0)
    def test_rotating_appearance_pool_includes_low_resolution(self):
        from photo.data_v5 import self_exercises
        rows=self.photo_rows(16)
        for i,r in enumerate(rows):
            r['weak_mask_quality']={'target_resolution':2048 if i<8 else 256}
        a=self_exercises(rows,'train',1,12,rotate=True)
        self.assertEqual(len({x[1]['sha256'] for x in a}),12)
        self.assertTrue(any(x[1]['weak_mask_quality']['target_resolution']==256 for x in a))
        self.assertTrue(any(x[1]['weak_mask_quality']['target_resolution']==2048 for x in a))
    def test_prepared_nine_views_reuse_two_encodes(self):
        from unittest.mock import patch
        from photo.network_v5 import all_views9
        from photo.views9 import cameras9
        torch.set_num_threads(2)
        model=PhotoV5().eval()
        r=torch.rand(1,2,3,128,128)
        p=torch.stack([pose_features((0,0)),pose_features((90,0))])[None]
        cam=cameras9('cpu')[None]
        with torch.no_grad():
            expected=torch.cat([model(r,cam[:,i:i+1],p,resolution=128) for i in range(9)],1)
            with patch.object(model,'encode',wraps=model.encode) as enc:
                actual=all_views9(model,r,p,resolution=128)
                self.assertEqual(enc.call_count,2)
            self.assertTrue(torch.allclose(actual,expected,atol=2e-5,rtol=1e-4))
    def test_prefetched_real_example_matches_normal_path(self):
        from photo.data_v5 import real_tensors
        from cs_v5_train import real_loss
        torch.set_num_threads(2)
        row=self.photo_rows(1,title='BMW 320i')[0]
        ex=([row],row,False);model=PhotoV5().eval()
        prepared=real_tensors(ex,'cpu',True)
        with torch.no_grad():
            a=real_loss(model,ex,'cpu',rng=random.Random(12))[0]
            b=real_loss(model,ex,'cpu',rng=random.Random(12),prepared=prepared)[0]
        self.assertTrue(torch.equal(a,b))
    def test_fragmented_silhouettes_are_rejected(self):
        from photo.losses_v5 import silhouette_integrity,view_quality9
        mask=torch.zeros(9,1,128,128,dtype=torch.bool)
        mask[:,:,40:80,25:100]=True
        self.assertEqual(silhouette_integrity(mask),1.)
        mask[0]=False
        mask[0,:,40:60,10:30]=True
        mask[0,:,40:60,50:70]=True
        mask[0,:,40:60,90:110]=True
        self.assertAlmostEqual(silhouette_integrity(mask),1/3)
        rgba=mask.float().expand(-1,4,-1,-1)*2-1
        self.assertFalse(view_quality9(rgba)['passed'])
        self.assertAlmostEqual(view_quality9(rgba)['connected_min'],1/3)
    def test_coarse_volume_cannot_permanently_erase_pixels(self):
        from unittest.mock import patch
        from photo.views9 import cameras9
        torch.set_num_threads(2)
        m=PhotoV5().eval()
        r=torch.rand(1,1,3,128,128)
        p=pose_features(None,True)[None,None]
        c=cameras9('cpu')[:1][None]
        with torch.no_grad():
            state=m.encode(r,p)
            # Zero projected occupancy, but strong photographic alpha evidence.
            projected=torch.zeros(1,64,32,32)
            coverage=torch.zeros(1,1,1,32,32)
            raw=torch.full((1,4,128,128),8.)
            with patch.object(m.geometry,'project',return_value=(projected,coverage)),patch.object(m,'decode_pixels',return_value=raw):
                out=m.decode(state,c,resolution=128)
            self.assertGreater(float(((out[:,:,3]+1)/2).min()),.9)
