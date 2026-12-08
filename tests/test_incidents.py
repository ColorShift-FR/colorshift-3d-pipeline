import json,sys,tempfile,unittest,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from incidents import classify,record,flush
class IncidentTests(unittest.TestCase):
    def test_privacy_and_dedupe(self):
        with tempfile.TemporaryDirectory() as d:
            secret='PRIVATE_TOKEN_XYZ'
            code=classify("ModuleNotFoundError: No module named 'numpy' "+secret)
            f=record('export',code,d,'a'*40)
            self.assertEqual(f,record('export',code,d,'a'*40))
            calls=[]
            def sender(args):
                calls.append(args)
                return subprocess.CompletedProcess(args,0,'[]' if args[1]=='list' else 'url','')
            self.assertEqual(flush(d,sender),0)
            self.assertEqual(flush(d,sender),0)
            self.assertEqual(len(calls),2)
            self.assertNotIn(secret,str(calls))
            self.assertIn('NUMPY_MISSING',str(calls))
    def test_offline_retry(self):
        with tempfile.TemporaryDirectory() as d:
            record('update','UPDATE_FAILED',d,'b'*40)
            self.assertEqual(flush(d,lambda a:subprocess.CompletedProcess(a,1,'','offline')),1)
            self.assertEqual(flush(d,lambda a:subprocess.CompletedProcess(a,0,'[]' if a[1]=='list' else 'url','')),0)
    def test_invalid_fields_never_sent(self):
        with tempfile.TemporaryDirectory() as d:
            f=record('private path','private token',d,'private revision')
            self.assertEqual(json.loads(f.read_text()),{'stage':'worker','code':'UNKNOWN','revision':'unknown'})
if __name__=='__main__':unittest.main()
