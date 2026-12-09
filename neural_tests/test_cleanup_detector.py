import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from cs_cleanup_detector import classify
class DetectorGateTests(unittest.TestCase):
    cats=['background','car','truck','person']
    def check(self,boxes,labels,scores):
        return classify(boxes,labels,scores,self.cats,1000,800)
    def test_single_dominant(self):
        self.assertTrue(self.check([[100,180,900,620]],[1],[.96])[0])
    def test_crop_and_interior_proxy(self):
        self.assertFalse(self.check([[0,180,900,620]],[1],[.96])[0])
        self.assertFalse(self.check([],[],[])[0])
        self.assertFalse(self.check([[100,180,900,620]],[1],[.5])[0])
    def test_secondary_car(self):
        self.assertFalse(self.check([[100,180,900,620],[600,100,900,250]],[1,1],[.96,.8])[0])
        self.assertTrue(self.check([[100,180,900,620],[20,20,50,45]],[1,1],[.96,.8])[0])
