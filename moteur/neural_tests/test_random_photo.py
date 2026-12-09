import sys,unittest,sqlite3,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from cs_random_references import split_for,random_candidates
from cs_v4_weak import canonical,project,mask_loss
class RandomPhotoTests(unittest.TestCase):
    def test_group_split_and_random_selection(self):
        self.assertEqual(split_for('bmw/m3/e46'),split_for('bmw/m3/g80'))
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'i.sqlite'
            with sqlite3.connect(db) as c:
                c.execute('CREATE TABLE photos (id TEXT, group_id TEXT, filename TEXT)')
                c.executemany('INSERT INTO photos VALUES (?,?,?)',[(str(i),f'make/model{i//2}/v{i%2}',f'car{i}.jpg') for i in range(60)])
            a=random_candidates(db,{'0','1'},42,12)
            b=random_candidates(db,{'0','1'},43,12)
            self.assertEqual(len(a),12)
            self.assertEqual(len({x['group_id'].split('/')[1] for x in a}),12)
            self.assertNotEqual([x['id'] for x in a],[x['id'] for x in b])
            self.assertFalse(any(x['id'] in ('0','1') for x in a))
    def test_projection_is_differentiable(self):
        torch.set_num_threads(2)
        logits=torch.full((1,32,32,32),-5.)
        logits[:,5:27,10:22,9:23]=5.
        logits.requires_grad_()
        front=project(logits.sigmoid(),0,0)
        side=project(logits.sigmoid(),90,0)
        self.assertEqual(front.shape,(1,48,48))
        self.assertGreater(float(side.sum()),float(front.sum()))
        target=torch.zeros_like(front);target[:,12:36,12:36]=1
        loss=mask_loss(canonical(front,48),target)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()),0)
