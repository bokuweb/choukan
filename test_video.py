import tempfile
import unittest
from pathlib import Path

import av
import cv2
import numpy as np

import pipeline as pl


def footage(path, kind):
    """左上だけが明るい映像を6コマ"""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("ffv1", rate=30)
        stream.codec_context.width, stream.codec_context.height, stream.codec_context.pix_fmt = 64, 48, kind
        for i in range(6):
            image = np.full((48, 64, 3), 40 + i, np.uint8)
            image[:20, :20] = 200
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
        out.mux(stream.encode())


class VideoTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = str(Path(folder.name) / "in.mkv")

    def read(self, cap):
        self.addCleanup(cap.release)
        out = []
        while cap.grab():
            out.append((round(cap.get(cv2.CAP_PROP_POS_MSEC)), cap.retrieve()[1]))
        return out

    def test_deep_colour_is_read_like_any_other_video(self):
        footage(self.path, "yuv420p10le")
        cap = pl.opened(self.path)
        self.assertIsInstance(cap, pl.Deep)
        self.assertEqual((cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), (64, 48))
        got, usual = self.read(cap), self.read(cv2.VideoCapture(self.path))
        self.assertEqual([t for t, _ in got], [t for t, _ in usual])
        self.assertEqual(len(got), 6)
        for i, (_, frame) in enumerate(got):
            self.assertAlmostEqual(int(frame[5, 5, 0]), 200, delta=4)
            self.assertAlmostEqual(int(frame[40, 50, 0]), 40 + i, delta=4)

    def test_turned_footage_matches_opencv(self):
        footage(self.path, "yuv420p10le")
        real = cv2.VideoCapture(self.path)

        class Turned:  # 上下逆に撮った映像を、OpenCVは自動で直して返す
            get, release = real.get, real.release
            read = staticmethod(lambda: (True, np.rot90(real.read()[1], 2)))

        frame = self.read(pl.Deep(self.path, Turned))[0][1]
        self.assertAlmostEqual(int(frame[-5, -5, 0]), 200, delta=4)

    def test_ordinary_video_is_left_to_opencv(self):
        footage(self.path, "yuv420p")
        cap = pl.opened(self.path)
        self.addCleanup(cap.release)
        self.assertNotIsInstance(cap, pl.Deep)


if __name__ == "__main__":
    unittest.main()
