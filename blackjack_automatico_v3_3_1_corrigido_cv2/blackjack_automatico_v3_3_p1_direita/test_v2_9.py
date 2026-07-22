import unittest
from counting_systems import summary
class V29Tests(unittest.TestCase):
    def test_hi_lo(self): self.assertEqual(summary(["2","5","A","K"])["counts"]["Hi-Lo"],0)
    def test_composition(self):
        s=summary(["A","2"]); self.assertEqual(s["remaining"],414); self.assertEqual(s["low"],159); self.assertEqual(s["high"],159)
    def test_probabilities(self):
        s=summary([]); self.assertAlmostEqual(s["p_low"]+s["p_neutral"]+s["p_high"],100)
if __name__=="__main__": unittest.main()
