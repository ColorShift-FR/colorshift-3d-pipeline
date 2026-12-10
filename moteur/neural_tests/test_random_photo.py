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
    def test_common_vehicle_priority(self):
        from cs_common_vehicles import is_common
        from cs_random_references import unsuitable_title
        from photo.data_v5 import preferred_order
        common=['renault/clio','peugeot/206','citroen/ds-3','ds-automobiles/ds-3','bmw/3-series','volkswagen/golf','audi/a3','dacia/sandero']
        self.assertTrue(all(is_common(g) for g in common))
        self.assertFalse(is_common('austin/1300'))
        self.assertFalse(is_common('bugatti/veyron'))
        self.assertTrue(unsuitable_title('Austin_chassis-Body_removed.jpg'))
        self.assertTrue(unsuitable_title('Fahrgestell eines Autos.jpg'))
        self.assertFalse(unsuitable_title('Renault Clio at a car show.jpg'))
        groups=['austin/1300','bugatti/veyron']+common
        ordered=preferred_order(groups,lambda g:g)
        self.assertEqual(sum(is_common(g) for g in ordered[:5]),4)
        self.assertEqual(set(ordered),set(groups))
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/'i.sqlite'
            ordinary=next(g for g in common if split_for(g)=='train')
            rare=next('rare/model'+str(i) for i in range(100) if split_for('rare/model'+str(i))=='train')
            with sqlite3.connect(db) as c:
                c.execute('CREATE TABLE photos (id TEXT, group_id TEXT, filename TEXT)')
                c.executemany('INSERT INTO photos VALUES (?,?,?)',[('1',rare+'/v1','Rare.jpg'),('2',ordinary+'/v1','Ordinary.jpg'),('3',ordinary+'/v1','Chassis.jpg')])
            first=random_candidates(db,set(),42,limit=1,priority='train')
            self.assertEqual(first[0]['id'],'2')
            fallback=random_candidates(db,{'2'},42,limit=1,priority='train')
            self.assertEqual(fallback[0]['id'],'1')
    def test_collection_time_budget_preserves_local_corpus(self):
        import cs_random_references as collector
        from contextlib import ExitStack
        from types import SimpleNamespace
        state=dict(schema=1,round=0,attempted=[],records=[],rejected=0,retry_after=0,carapi_retry_after=9999999999,preferred_provider='WIKIDATA_DIRECT_V1')
        rows=[dict(id=str(i),group_id='renault/clio',filename=f'Clio {i}.jpg') for i in range(3)]
        progress=[]
        with tempfile.TemporaryDirectory() as d,ExitStack() as stack:
            root=Path(d)
            for name,value in [('AUTO',root),('CACHE',root/'cache'),('STATE',root/'collection.json')]:
                stack.enter_context(patch.object(collector,name,value))
            for name,value in [('initialize',None),('read_state',state),('migrate_filter',False),('valid_records',[]),('random_candidates',rows),('carapi_available',False),('TrainingFilter',object()),('blocked_ids',set()),('save',None)]:
                stack.enter_context(patch.object(collector,name,return_value=value))
            stack.enter_context(patch.object(collector.shutil,'disk_usage',return_value=SimpleNamespace(free=collector.MIN_FREE+1)))
            clock=stack.enter_context(patch.object(collector.time,'monotonic',return_value=100.))
            def attempt(*args,**kwargs):
                clock.return_value=195.
                return None
            candidate=stack.enter_context(patch.object(collector,'cache_candidate',side_effect=attempt))
            status,local=collector.collect_round(8,max_seconds=90,progress=lambda *v:progress.append(v))
            self.assertEqual(status,'TIME_BUDGET')
            self.assertEqual(local,[])
            self.assertEqual(candidate.call_count,1)
            self.assertEqual(state['attempted'],['0'])
            self.assertEqual(progress[-1],(1,3,0))
