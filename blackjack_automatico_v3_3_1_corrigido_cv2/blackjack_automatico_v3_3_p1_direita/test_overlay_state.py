import unittest
from live_state import ZoneState

class ZoneStateTests(unittest.TestCase):
    def test_requires_two_frames(self):
        state=ZoneState(); self.assertEqual(state.update(["8"]),[]); self.assertEqual(state.update(["8"]),["8"])
    def test_does_not_repeat(self):
        state=ZoneState(); state.update(["2"]); state.update(["2"]); self.assertEqual(state.update(["2"]),[])
    def test_adds_only_new_suffix(self):
        state=ZoneState(); state.update(["8"]); state.update(["8"]); state.update(["8","3"])
        self.assertEqual(state.update(["8","3"]),["3"])
    def test_reset_after_blank(self):
        state=ZoneState(); state.update(["K"]); state.update(["K"])
        state.update([]); state.update([]); state.update([])
        state.update(["4"]); self.assertEqual(state.update(["4"]),["4"])

if __name__ == "__main__": unittest.main()
