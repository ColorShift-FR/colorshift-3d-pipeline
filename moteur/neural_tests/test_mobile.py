import base64,http.client,io,json,sys,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
ENGINE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ENGINE))
sys.path.insert(0,str(ENGINE/'scripts'))
from mobile.server import Handler,Store,atomic_json,safe_file
from http.server import ThreadingHTTPServer

class MobileTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.local=Path(self.tmp.name)/'local';self.store=Store(self.local)
        self.store.cache.mkdir(parents=True)
        im=Image.new('RGBA',(12,12),'red')
        im.save(self.store.cache/'sample.png')
        atomic_json(self.local/'v4-auto'/'collection.json',{'records':[{
            'id':'commons-123','file':'sample.png','weak_mask':'sample.png','group':'renault/clio','sha256':'a'*64}]})
        self.store.preview.mkdir(parents=True)
        b=io.BytesIO();im.save(b,format='PNG');self.png=b.getvalue()
        uri='data:image/png;base64,'+base64.b64encode(self.png).decode()
        self.html=''.join(f'<figure><img src="{uri}"><figcaption>{i:02d} · az 0° / él 0°</figcaption></figure>' for i in range(1,21))
        (self.store.preview/'index.html').write_text(self.html,encoding='utf-8')
        self.http=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.http.store=self.store;self.http.password='test-secret';self.http.session='test-session'
        self.thread=threading.Thread(target=self.http.serve_forever,daemon=True);self.thread.start()
        self.host='pc.example.ts.net:8443'
    def tearDown(self):
        self.http.shutdown();self.http.server_close();self.thread.join();self.tmp.cleanup()
    def req(self,path,data=None,cookie=None,origin=None,host=None):
        headers={'Host':host or self.host}
        if cookie:headers['Cookie']=cookie
        body=None
        if data is not None:
            body=json.dumps(data).encode();headers.update({'Content-Type':'application/json','Origin':origin or 'https://'+self.host,'X-CS-Request':'1'})
        conn=http.client.HTTPConnection('127.0.0.1',self.http.server_port,timeout=5)
        try:
            conn.request('POST' if data is not None else 'GET',path,body,headers)
            res=conn.getresponse();return res.status,dict(res.getheaders()),res.read()
        finally:conn.close()
    def login(self):
        code,headers,_=self.req('/api/login',{'password':'test-secret'})
        self.assertEqual(code,200);self.assertIn('Secure',headers['Set-Cookie'])
        return headers['Set-Cookie'].split(';')[0]
    def test_authentication_and_origin(self):
        self.assertEqual(self.req('/api/status')[0],401)
        self.assertEqual(self.req('/preview/index.html')[0],401)
        self.assertEqual(self.req('/api/login',{'password':'test-secret'},origin='https://evil.example')[0],403)
        self.assertEqual(self.req('/',host='evil.example')[0],403)
        self.assertEqual(self.req('/api/login',{'password':'wrong'})[0],401)
        cookie=self.login()
        self.assertEqual(self.req('/api/status',cookie=cookie)[0],200)
        self.assertEqual(self.req('/api/thumb/commons-123',cookie=cookie)[0],200)
        self.assertEqual(self.req('/api/thumb/../../sample.png',cookie=cookie)[0],404)
        self.assertEqual(self.req('/api/control',{'action':'shell'},cookie=cookie)[0],400)
        self.assertEqual(self.req('/api/logout',{},cookie=cookie)[0],200)
        self.assertEqual(self.req('/api/status',cookie=cookie)[0],401)
    def test_reviews_and_pause(self):
        cookie=self.login()
        self.assertEqual(self.req('/api/review',{'id':'commons-123','decision':'rejected','reason':'incomplete'},cookie=cookie)[0],200)
        self.assertEqual(self.store.reference_list(mode='pending')['total'],0)
        self.assertEqual(self.store.reference_list(mode='rejected')['total'],1)
        from cs_random_references import blocked_ids
        with patch('cs_random_references.ROOT',self.local.parent),patch('cs_random_references.AUTO',self.local/'v4-auto'),patch('cs_random_references.CONFIG',self.local/'absent.json'),patch('cs_random_references.old_ids',side_effect=set),patch('cs_random_references.default_library',return_value=self.local/'absent'):
            self.assertIn('commons-123',blocked_ids())
            self.store.review('commons-123','pending','')
            self.assertNotIn('commons-123',blocked_ids())
        self.assertEqual(self.req('/api/control',{'action':'pause'},cookie=cookie)[0],200)
        self.assertTrue(self.store.pause_requested())
        self.assertEqual(self.req('/api/control',{'action':'resume'},cookie=cookie)[0],200)
        self.assertFalse(self.store.pause_requested())
        self.assertTrue((self.store.cache/'sample.png').is_file())
    def test_gallery_and_feedback_bound_to_snapshot(self):
        cookie=self.login()
        code,_,data=self.req('/api/gallery',cookie=cookie);self.assertEqual(code,200)
        g=json.loads(data);self.assertEqual(len(g['views']),20)
        payload=dict(view=3,reason='missing_details',preview_id=g['preview_id'])
        self.assertEqual(self.req('/api/feedback',payload,cookie=cookie)[0],200)
        self.assertEqual(len(list(self.store.feedback.glob('*.json'))),1)
        self.assertEqual(next(self.store.feedback.glob('*.png')).read_bytes(),self.png)
        (self.store.preview/'index.html').write_text(self.html+'changed',encoding='utf-8')
        self.assertEqual(self.req('/api/feedback',payload,cookie=cookie)[0],400)
        self.assertIsNone(safe_file(self.store.preview,'../training-dashboard.json'))
    def test_program_endpoint_requires_auth_and_restricts_actions(self):
        from mobile.programs import Programs
        from unittest.mock import Mock
        programs=Programs(self.local.parent,self.local)
        self.http.programs=programs
        self.assertEqual(self.req('/api/program',{'action':'start'})[0],401)
        cookie=self.login()
        self.assertEqual(self.req('/api/program',{'action':'shell'},cookie=cookie)[0],400)
        self.assertEqual(self.req('/api/program',{'action':'start'},cookie=cookie,origin='https://evil.example')[0],403)
        with patch.object(programs,'submit',return_value={'busy':True,'phase':'queued'}) as submit:
            code,_,body=self.req('/api/program',{'action':'update_restart'},cookie=cookie)
            self.assertEqual(code,202)
            submit.assert_called_once_with('update_restart')
            self.assertTrue(json.loads(body)['busy'])
    def test_preview_choice_authenticated_and_queued(self):
        self.assertEqual(self.req('/api/preview-choice')[0],401)
        cookie=self.login()
        self.assertEqual(self.req('/api/preview-choice',{'mode':'group','group':'unknown'},cookie=cookie)[0],400)
        code,_,body=self.req('/api/preview-choice',{'mode':'group','group':'renault/clio'},cookie=cookie)
        self.assertEqual(code,202)
        state=json.loads(body);self.assertTrue(state['pending'])
        self.assertEqual(state['request']['group'],'renault/clio')
        atomic_json(self.local/'mobile'/'preview-result.json',{'request_id':state['request']['id'],'group':'renault/clio','cycle':101,'state':'applied'})
        self.assertFalse(self.store.preview_selection()['pending'])
        self.assertEqual(self.req('/api/preview-choice',{'mode':'next'},cookie=cookie)[0],202)
        self.assertTrue(self.store.preview_selection()['pending'])
    def test_session_survives_reload_but_not_logout_or_new_launcher(self):
        from mobile.server import ReloadSession
        path=self.local/'mobile'/'session-epoch.json'
        self.http.reload_session=ReloadSession(self.http.password,path)
        cookie=self.login()
        self.assertEqual(self.req('/api/status',cookie=cookie)[0],200)
        # Simulate the server being recreated by the same supervisor.
        self.http.reload_session=ReloadSession(self.http.password,path)
        self.assertEqual(self.req('/api/status',cookie=cookie)[0],200)
        self.assertEqual(self.req('/api/logout',{},cookie=cookie)[0],200)
        self.http.reload_session=ReloadSession(self.http.password,path)
        self.assertEqual(self.req('/api/status',cookie=cookie)[0],401)
        new_cookie=self.login()
        self.assertNotEqual(cookie,new_cookie)
        self.http.reload_session=ReloadSession('new-launcher-secret',path)
        self.assertEqual(self.req('/api/status',cookie=new_cookie)[0],401)
        stored=json.loads(path.read_text())
        self.assertEqual(set(stored),{'nonce'})
        self.assertNotIn(self.http.password,path.read_text())
    def test_manual_angle_label_bound_to_photo_and_authenticated(self):
        from cs_angle_labels import read_label
        self.assertEqual(self.req('/api/angle-label',{'id':'commons-123','angle':3})[0],401)
        cookie=self.login()
        self.assertEqual(self.req('/api/angle-label',{'id':'commons-123','angle':True},cookie=cookie)[0],400)
        self.assertEqual(self.req('/api/angle-label',{'id':'commons-123','angle':21},cookie=cookie)[0],400)
        self.assertEqual(self.req('/api/angle-label',{'id':'commons-123','angle':0},cookie=cookie)[0],200)
        row=self.store.records()['commons-123']
        self.assertEqual(read_label(self.store.angle_labels,row),0)
        self.assertIsNone(read_label(self.store.angle_labels,{**row,'sha256':'b'*64}))
        self.assertEqual(self.store.reference_groups(mode='angles')['total'],0)
        self.assertEqual(self.req('/api/angle-label',{'id':'commons-123','angle':None},cookie=cookie)[0],200)
        self.assertEqual(self.store.reference_groups(mode='angles')['total'],1)
    def test_nine_gallery_and_feedback_bounds(self):
        cookie=self.login()
        (self.store.preview/'index.html').write_text(self.html.split('<figure>')[0]+'<figure>'+'<figure>'.join(self.html.split('<figure>')[1:10]),encoding='utf-8')
        code,_,data=self.req('/api/gallery',cookie=cookie)
        self.assertEqual(code,200)
        gallery=json.loads(data)
        self.assertEqual(len(gallery['views']),9)
        self.assertEqual(self.req('/api/feedback',dict(view=10,reason='same_angle',preview_id=gallery['preview_id']),cookie=cookie)[0],400)
        self.assertEqual(self.req('/api/feedback',dict(view=9,reason='same_angle',preview_id=gallery['preview_id']),cookie=cookie)[0],200)
    def test_quality_status_distinguishes_candidate_and_retained_model(self):
        atomic_json(self.local/'v6-2k-weights'/'report.json',dict(cycle=123,
            photo_ready=True,candidate_photo_ready=False,metrics=dict(metrics_version=9,
            gallery_order=1.,gallery_iou=.846,top_iou=.88,real_angle_count=0,
            real_angle_accuracy=None,hr_val_groups=2,heldout_groups=3,pose_count=12,
            passed_fraction=0.,texture_ratio=.094)))
        cookie=self.login()
        code,_,body=self.req('/api/status',cookie=cookie)
        self.assertEqual(code,200)
        result=json.loads(body)
        self.assertEqual(result['report_cycle'],123)
        self.assertTrue(result['photo_ready'])
        self.assertFalse(result['candidate_photo_ready'])
        self.assertEqual(result['metrics']['gallery_order'],1.)
        self.assertIsNone(result['metrics']['real_angle_accuracy'])
        self.assertEqual(result['metrics']['passed_fraction'],0.)
        self.assertEqual(result['metrics']['hr_val_groups'],2)
    def test_parallel_collection_status_isolated_to_current_worker(self):
        atomic_json(self.local/'worker.json',{'run_id':'active-token','pid':123})
        path=self.local/'v4-auto'/'parallel-collection.json'
        atomic_json(path,{'run_id':'old-token','status':'COLLECTING','done':3})
        self.assertEqual(self.store.status()['collection'],{})
        atomic_json(path,{'run_id':'active-token','status':'COLLECTING','done':4,'total':24,'accepted':2,'updated':123})
        self.assertEqual(self.store.status()['collection']['done'],4)
        self.assertNotIn('run_id',self.store.status()['collection'])
        (self.local/'worker.json').unlink()
        self.assertEqual(self.store.status()['collection'],{})
    def test_reference_pilot_is_authenticated_and_read_only(self):
        from cs_reference_pilot import MODEL,REVISION
        row=self.store.records()['commons-123'];row['weak_mask_sha256']='b'*64
        atomic_json(self.local/'v4-auto'/'collection.json',{'records':[row]})
        item=dict(id=row['id'],sha256=row['sha256'],mask_sha256=row['weak_mask_sha256'],decision='accepted',angle=16,reason='complete')
        atomic_json(self.local/'mobile'/'reference-pilot.json',dict(schema=1,model=MODEL,revision=REVISION,phase='READY',selection=[item],items=[item]))
        self.assertEqual(self.req('/api/reference-pilot')[0],401)
        cookie=self.login()
        code,_,body=self.req('/api/reference-pilot',cookie=cookie)
        self.assertEqual(code,200)
        result=json.loads(body)
        self.assertEqual(result['items'][0]['angle'],16)
        self.assertEqual(result['items'][0]['manual_decision'],'pending')
        self.assertFalse(self.store.reviews.exists())
        self.assertFalse(self.store.angle_labels.exists())
        self.assertEqual(self.store.reference_list(mode='angles')['total'],1)
        row['weak_mask_sha256']='c'*64
        atomic_json(self.local/'v4-auto'/'collection.json',{'records':[row]})
        self.assertEqual(self.store.reference_pilot()['items'],[])
