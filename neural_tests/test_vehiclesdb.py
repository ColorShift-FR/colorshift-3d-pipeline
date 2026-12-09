import sys,unittest,io,json,tempfile,os
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from email.message import Message
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import cs_vehiclesdb as v
class Response(io.BytesIO):
    pass
class Tests(unittest.TestCase):
    def setUp(self):
        self.env=patch.dict(os.environ,{'VEHICLESDB_API_KEY':'vdb_sk_test_only'})
        self.env.start();self.addCleanup(self.env.stop)
    def answer(self):
        return {'match':{'id':'car/volkswagen/golf','confidence':.97},'ambiguous':False,'alternates':[]}
    def error(self,status,code,**headers):
        h=Message()
        for k,x in headers.items():h[k.replace('_','-')]=x
        return HTTPError(v.RESOLVE,status,'error',h,io.BytesIO(json.dumps({'error':code}).encode()))
    def test_request(self):
        def transport(req,timeout):
            self.assertEqual(req.full_url,v.RESOLVE)
            self.assertEqual(req.get_method(),'POST')
            self.assertEqual(json.loads(req.data),{'input':'VW Golf','kind_hint':'car'})
            self.assertEqual(req.get_header('Authorization'),'Bearer vdb_sk_test_only')
            return Response(json.dumps(self.answer()).encode())
        data=v.resolve('VW Golf',transport=transport)
        self.assertEqual(v.choose_match(data,emit=lambda x:None),'car/volkswagen/golf')
    def test_402(self):
        with self.assertRaises(v.ResolverError) as e:
            v.resolve('VW Golf',transport=lambda *a,**k:(_ for _ in ()).throw(self.error(402,'insufficient_credits')))
        self.assertEqual(e.exception.code,'insufficient_credits')
    def test_retry(self):
        calls=[];wait=[]
        def transport(*a,**k):
            calls.append(1)
            if len(calls)==1:raise self.error(429,'rate_limited',Retry_After='2')
            return Response(json.dumps(self.answer()).encode())
        v.resolve('VW Golf',transport=transport,sleep=wait.append)
        self.assertEqual(wait,[2.]);self.assertEqual(len(calls),2)
    def test_unsafe_redirect(self):
        with self.assertRaises(v.ResolverError) as e:
            v.resolve('VW Golf',transport=lambda *a,**k:(_ for _ in ()).throw(self.error(301,'moved_permanently',Location='https://evil.example/api/v1/resolve')))
        self.assertEqual(e.exception.code,'unsafe_redirect')
    def test_no_guess_and_save_successor(self):
        data={'match':None,'ambiguous':True,'alternates':[{'id':'car/volkswagen/golf'}]}
        self.assertIsNone(v.choose_match(data,ask=lambda x:'',emit=lambda x:None))
        ident=v.choose_match(data,ask=lambda x:'1',emit=lambda x:None)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'request.json';p.write_text('{"name":"VW Golf"}')
            v.save_request(p,v.identity_record(ident,data))
            v.refresh_id_from_redirect(p,ident,'car/volkswagen/golf-new')
            raw=p.read_text()
            self.assertNotIn('vdb_sk_',raw)
            self.assertIn(v.CREDIT_HTML.replace('"','\\"'),raw)
            self.assertEqual(json.loads(raw)['vehiclesdb']['id'],'car/volkswagen/golf-new')
