import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from incidents import validator_codes,normalize
class ValidatorIncidentTests(unittest.TestCase):
    def test_only_known_error_codes(self):
        raw=json.dumps({'issues':{'messages':[{'severity':0,'code':'MESH_PRIMITIVE_TOO_FEW_TEXCOORDS','message':'private path'},{'severity':0,'code':'PRIVATE_TOKEN'},{'severity':1,'code':'BUFFER_VIEW_TOO_LONG'}]}})
        self.assertEqual(validator_codes(raw),['GLTF_MESH_PRIMITIVE_TOO_FEW_TEXCOORDS'])
        self.assertEqual(normalize('validate',validator_codes(raw)[0],'a'*40)['code'],'GLTF_MESH_PRIMITIVE_TOO_FEW_TEXCOORDS')
    def test_invalid_payload(self):
        self.assertEqual(validator_codes('not json'),['GLTF_INVALID'])
