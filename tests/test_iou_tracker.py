import unittest
from src.iou_tracker import IoUTracker, box_iou

class TrackerTests(unittest.TestCase):
    def test_iou_identical(self):
        self.assertAlmostEqual(box_iou([0,0,10,10],[0,0,10,10]),1.0)
    def test_id_persists(self):
        t=IoUTracker()
        a=t.update([[10,10,50,80]])[0]["id"]
        b=t.update([[12,11,52,81]])[0]["id"]
        self.assertEqual(a,b)
    def test_empty_update(self):
        self.assertEqual(IoUTracker().update([]),[])
    def test_new_object_gets_new_id(self):
        t=IoUTracker(iou_threshold=.3)
        a=t.update([[0,0,10,10]])[0]["id"]
        b=t.update([[100,100,120,120]])[0]["id"]
        self.assertNotEqual(a,b)

if __name__ == "__main__":
    unittest.main()
