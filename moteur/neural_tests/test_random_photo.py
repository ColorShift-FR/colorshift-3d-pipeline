import sys,unittest,sqlite3,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import torch
from cs_random_references import split_for,random_candidates,prioritize_carapi,resolve_carapi,carapi_available,pause_carapi,resume_carapi
from unittest.mock import patch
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
    def test_carapi_priority_and_attempt_dedup(self):
        rows=[dict(id='1',group_id='ford/focus/mk1'),dict(id='2',group_id='ford/focus/mk2'),dict(id='3',group_id='bmw/m3/e46')]
        plan=prioritize_carapi(rows,set())
        self.assertEqual([r['id'] for r in plan],['wikidata:ford/focus','wikidata:bmw/m3','1','2','3'])
        self.assertEqual(prioritize_carapi(rows,{'wikidata:ford/focus'})[0]['id'],'wikidata:bmw/m3')
        self.assertEqual(len(prioritize_carapi(rows,set(),limit=1)),4)
    def test_carapi_never_invents_generation(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'i.sqlite'
            with sqlite3.connect(db) as c:
                c.execute('CREATE TABLE photos (group_id TEXT, filename TEXT)')
                c.execute('INSERT INTO photos VALUES (?,?)',('ford/focus/mk1','Ford Focus.jpg'))
            row=dict(id='wikidata:ford/focus',group_id='ford/focus')
            with patch('cs_random_references.carapi_photo',return_value={'filename':'File:Ford_Focus.jpg','provider':'Wikidata/direct'}):
                self.assertEqual(resolve_carapi(row,db)['group_id'],'ford/focus/mk1')
            with patch('cs_random_references.carapi_photo',return_value={'filename':'other.jpg','provider':'Wikidata/direct'}):
                self.assertEqual(resolve_carapi(row,db)['group_id'],'ford/focus')
    def test_carapi_network_backoff(self):
        state={}
        self.assertTrue(carapi_available(state,100))
        self.assertEqual(pause_carapi(state,100),900)
        self.assertFalse(carapi_available(state,999))
        self.assertTrue(carapi_available(state,1000))
        self.assertEqual(pause_carapi(state,1000),1800)
        self.assertEqual(pause_carapi(state,2800),3600)
        self.assertEqual(pause_carapi(state,6400),3600)
        resume_carapi(state)
        self.assertTrue(carapi_available(state,6401))
        self.assertEqual(pause_carapi(state,6500),900)
    def test_direct_wikidata_exact_model_and_photo(self):
        from cs_carimages import wikidata_photo
        def claim(value,rank='normal'):
            return dict(rank=rank,mainsnak=dict(datavalue=dict(value=value)))
        entity=dict(labels={'en':{'value':'Ford Focus'}},aliases={},claims={
            'P31':[claim({'id':'Q59773381'})],
            'P18':[claim('Old.jpg','deprecated'),claim('Focus.jpg','preferred')]})
        search={'search':[{'id':'Q209029'},{'id':'Q999'}]}
        other=dict(labels={'en':{'value':'Ford Focus Mk I'}},aliases={},claims=entity['claims'])
        result={'entities':{'Q209029':entity,'Q999':other}}
        with patch('cs_carimages.wikidata_query',side_effect=[search,result]) as api:
            self.assertEqual(wikidata_photo('Ford','Focus'),dict(filename='Focus.jpg',provider='Wikidata/direct',provider_reference='Q209029'))
            self.assertEqual(api.call_args_list[0].kwargs['action'],'wbsearchentities')
        with patch('cs_carimages.wikidata_query',side_effect=[search,{'entities':{'Q999':other}}]):
            self.assertIsNone(wikidata_photo('Ford','Focus'))
        with patch('cs_carimages.wikidata_query',side_effect=[search,{'entities':{'Q209029':entity,'Q999':entity}}]):
            self.assertIsNone(wikidata_photo('Ford','Focus'))
    def test_wikidata_network_error_and_no_results(self):
        from urllib.error import URLError
        from cs_carimages import wikidata_photo,provider_error_detail
        with patch('cs_carimages.wikidata_query',return_value={'search':[]}):
            self.assertIsNone(wikidata_photo('Ford','Focus'))
        err=URLError('certificate verify failed')
        err.provider_host='www.wikidata.org'
        self.assertIn('certificate verify failed',provider_error_detail(err))
        self.assertIn('www.wikidata.org',provider_error_detail(err))
        with patch('cs_carimages.json_endpoint',side_effect=err):
            with self.assertRaises(URLError):wikidata_photo('Ford','Focus')
