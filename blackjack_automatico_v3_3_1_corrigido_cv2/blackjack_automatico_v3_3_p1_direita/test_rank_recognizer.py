import unittest

try:
    import cv2
    import numpy as np
    from rank_recognizer import BuiltinRankRecognizer, RANKS
except ImportError:
    cv2 = None


@unittest.skipIf(cv2 is None, "OpenCV instalado pelo instalador no Windows")
class RankRecognizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = BuiltinRankRecognizer()

    def test_embedded_alphabet(self):
        for rank in RANKS:
            image = np.zeros((96, 76), np.uint8)
            size, _ = cv2.getTextSize(rank, cv2.FONT_HERSHEY_DUPLEX, .96, 2)
            cv2.putText(image, rank, ((76-size[0])//2, (96+size[1])//2),
                        cv2.FONT_HERSHEY_DUPLEX, .96, 255, 2, cv2.LINE_AA)
            label, confidence = self.reader.classify(image)
            self.assertEqual(label, rank)
            self.assertGreaterEqual(confidence, .43)


if __name__ == "__main__":
    unittest.main()
