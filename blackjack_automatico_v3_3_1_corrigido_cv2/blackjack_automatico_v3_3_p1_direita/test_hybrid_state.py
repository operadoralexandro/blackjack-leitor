import unittest
from live_state import ZoneState

class HybridStateTests(unittest.TestCase):
    def test_confirms_only_after_two_frames(self):
        state = ZoneState()
        self.assertEqual(state.update(["A", "7"]), [])
        self.assertEqual(state.update(["A", "7"]), ["A", "7"])

    def test_does_not_repeat_persistent_cards(self):
        state = ZoneState()
        state.update(["10", "6"]); state.update(["10", "6"])
        self.assertEqual(state.update(["10", "6"]), [])

    def test_adds_only_new_card(self):
        state = ZoneState()
        state.update(["8", "8"]); state.update(["8", "8"])
        state.update(["8", "8", "3"])
        self.assertEqual(state.update(["8", "8", "3"]), ["3"])

if __name__ == "__main__": unittest.main()
