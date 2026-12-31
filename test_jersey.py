import unittest

import cv2
import numpy as np

import jersey


def shirt(text, size=130):
    """色の付いた服に番号を描いた、人の箱1つ分の画像"""
    img = np.full((300, 150, 3), (60, 110, 60), np.uint8)
    cv2.rectangle(img, (30, 45), (120, 180), (190, 60, 90), -1)
    if text:
        (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 6)
        cv2.putText(img, text, (75 - w // 2, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (250, 250, 250), 6, cv2.LINE_AA)
    return jersey.torso(img, (0, 0, 150, 300))


class JerseyTest(unittest.TestCase):
    def test_reads_clear_numbers(self):
        reader = jersey.Reader()
        for text in ("4", "7", "10", "23"):
            reader.add(shirt(text))
        read = reader.finish()
        self.assertEqual(read[:, :100].argmax(axis=1).tolist(), [4, 7, 10, 23])
        np.testing.assert_allclose(read.sum(axis=1), 1, atol=1e-4)

    def test_no_people(self):
        self.assertEqual(jersey.Reader().finish().shape, (0, 101))

    def test_box_outside_the_picture(self):
        self.assertEqual(jersey.torso(np.zeros((50, 50, 3), np.uint8), (60, 60, 80, 90)).shape, (jersey.SIZE, jersey.SIZE, 3))

    def test_video_without_numbers_is_ignored(self):
        read = np.zeros((100, 101))
        read[:, jersey.NONE] = 1
        read[:8] = np.eye(101)[1]  # しわを1と読んだ
        self.assertEqual(jersey.plausible(read).argmax(axis=1).tolist(), [jersey.NONE] * 100)
        read[:30] = np.eye(101)[1]
        self.assertEqual((jersey.plausible(read).argmax(axis=1) == 1).sum(), 30)


if __name__ == "__main__":
    unittest.main()
