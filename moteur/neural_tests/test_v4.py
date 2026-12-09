import sys,unittest,tempfile,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from cs_v4_models import PhotoV4,MeshV3,pose_features,PRIMARY,cameras,all_views,photo_loss
from cs_carimages import admissible,import_index,groups,records,group_from_url
class V4Tests(unittest.TestCase):
    def test_two_four_and_extra(self):
        torch.set_num_threads(2);torch.manual_seed(4)
        model=PhotoV4()
        refs=torch.rand(1,5,3,128,128)*2-1
        poses=torch.stack([pose_features(p) for p in PRIMARY]+[pose_features(None,False)])[None]
        pred=model(refs[:,:4],cameras('cpu')[None,:2],poses[:,:4])
        loss=photo_loss(pred,torch.zeros_like(pred));loss.backward();self.assertTrue(torch.isfinite(loss))
        model.eval()
        with torch.no_grad():
            a=all_views(model,refs[:,:2],poses[:,:2])
            b=all_views(model,refs,poses)
            self.assertEqual(a.shape,(1,20,4,128,128));self.assertFalse(torch.allclose(a,b))
            self.assertEqual(MeshV3()(b).shape,(1,32,32,32))
            with self.assertRaises(ValueError):model.encode(torch.rand(1,6,3,128,128))
            self.assertFalse(torch.allclose(model.encode(refs[:,:4],poses[:,:4]),model.encode(refs[:,:4],poses[:,:4].flip(1))))
    def test_rights_index(self):
        r=dict(photo_id='1',source_filename='Volkswagen Golf.jpg',source_page_url='https://commons.wikimedia.org/wiki/File:Golf.jpg',carimages_url='https://carimages.org/cars/volkswagen/golf/vii/#p-1',license_url='https://creativecommons.org/licenses/by/4.0/',share_alike='0',allows_derivatives='1',attribution_required='1',creator_name='Test author',credit_text='Credit',width='1600',height='1000')
        self.assertIsNotNone(admissible(r));self.assertIsNone(admissible(dict(r,share_alike='1')))
        self.assertIsNone(admissible(dict(r,license_url='https://creativecommons.org/licenses/by-nc/4.0/')))
        self.assertIsNone(admissible(dict(r,creator_name='')))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'data.csv';db=root/'index.sqlite'
            with p.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerow(r);w.writerow(dict(r,photo_id='2',share_alike='1'))
            self.assertEqual(import_index(p,db)['eligible'],1)
            self.assertEqual(groups('Volkswagen Golf',db)[0][0],'volkswagen/golf/vii')
            self.assertEqual(len(records('volkswagen/golf/vii',db)),1)
            self.assertEqual(groups('BMW M3',db),[])
