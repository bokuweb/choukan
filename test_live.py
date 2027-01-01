import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException

import app
import jersey
import live
import pipeline as pl

H, _ = pl.fit_homography([[100, 100], [500, 100], [500, 340], [100, 340]], [[0, 0], [11, 0], [11, 15], [0, 15]])


def footage(path, seconds=4):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    for i in range(int(seconds * 30)):
        out.write(np.full((360, 640, 3), 80 + i % 50, np.uint8))
    out.release()


def walker(frame):
    walker.n += 1
    x = 200 + walker.n
    return [(x, 150, x + 20, 220)], []


class LiveTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)

    def grow(self):
        g = live.Growing(self.dir / "out.mp4")
        self.addCleanup(g.reader.close)
        self.addCleanup(g.writer.close)
        return g

    def test_parts_are_kept_in_order(self):
        g = self.grow()
        g.push(0, b"ab")
        g.push(0, b"ab")  # 通信のやり直し
        with self.assertRaises(ValueError):
            g.push(2, b"ef")
        g.push(1, b"cd")
        self.assertEqual(g.seek(0, 2), -1)  # まだ長さは分からない
        self.assertEqual(g.read(3), b"abc")
        g.finish()
        self.assertEqual(g.read(9), b"d")
        self.assertEqual((self.dir / "out.mp4").read_bytes(), b"abcd")
        with self.assertRaises(ValueError):
            g.push(2, b"ef")

    def test_reader_waits_for_more(self):
        g = self.grow()
        got = []
        t = threading.Thread(target=lambda: got.append(g.read(4)))
        t.start()
        g.push(0, b"ab")
        t.join(.1)
        self.assertTrue(t.is_alive())
        g.push(1, b"cd")
        t.join(5)
        self.assertEqual(got, [b"abcd"])

    def test_follow_a_recording(self):
        footage(self.dir / "in.mp4")
        data, g, got = (self.dir / "in.mp4").read_bytes(), self.grow(), []
        for n in range(4):
            g.push(n, data[n * len(data) // 4:(n + 1) * len(data) // 4])
        g.finish()
        walker.n = 0
        live.follow(g, H, True, (640, 360), lambda *x: got.append(x), walker)
        result, found, until = got[-1]
        self.assertAlmostEqual(until, 4, delta=.1)
        self.assertEqual(len(result["tracks"]), 1)
        self.assertGreater(result["tracks"][0]["seconds"], 3)
        self.assertIn("stats", found)
        self.assertNotIn("OPENCV_FFMPEG_CAPTURE_OPTIONS", os.environ)

    def test_size_must_match_the_calibration(self):
        footage(self.dir / "in.mp4", 1)
        g = self.grow()
        g.push(0, (self.dir / "in.mp4").read_bytes())
        g.finish()
        with self.assertRaisesRegex(ValueError, "大きさ"):
            live.follow(g, H, True, (360, 640), print, walker)

    def test_start_needs_live_mode(self):
        with self.assertRaises(HTTPException):
            app.start("mp4")


class AnalyzerTest(unittest.TestCase):
    def look(self, detect):
        return pl.Analyzer(detect, H, True, (640, 360), 30)

    def test_slow_detection_keeps_the_order(self):
        def detect(frame):
            n = int(frame[0, 0, 0])
            time.sleep(.02 if n % 2 else 0)
            return [(200 + n, 150, 220 + n, 220)], []

        look = self.look(detect)
        for i in range(30):
            look.add(i / 30, lambda: np.full((360, 640, 3), i, np.uint8))
        look.finish()
        self.assertEqual([(round(t * 30), boxes[0][0] - 200) for t, boxes, *_ in look.seen], [(i, i) for i in range(0, 30, 3)])

    def test_large_frames_are_reduced_and_boxes_put_back(self):
        sizes = []

        def detect(frame):
            sizes.append(frame.shape[:2])
            return [(200, 150, 220, 220)], [(10, 20, 30, 40, .5)]

        look = pl.Analyzer(detect, H, True, (3840, 2160), 30)
        look.add(0, lambda: np.zeros((2160, 3840, 3), np.uint8))
        look.finish()
        self.assertEqual(sizes, [(1080, 1920)])
        self.assertEqual(look.seen[0][1], [(400, 300, 440, 440)])
        self.assertEqual(look.balls[0][1], [(20, 40, 60, 80, .5)])

    def test_failed_detection_is_reported(self):
        look = self.look(lambda frame: 1 / 0)
        look.add(0, lambda: np.zeros((360, 640, 3), np.uint8))
        with self.assertRaises(ZeroDivisionError):
            look.finish()


class TeamTest(unittest.TestCase):
    def test_teams_keep_their_side(self):
        track = lambda x, team: {"team": team, "points": [[i / 10, x + i / 50, 5] for i in range(60)]}
        teams = lambda tracks: [k["team"] for k in pl.keep_teams(tracks, [track(1, 0), track(6, 1)])]
        self.assertEqual(teams([track(1, 1), track(6, 0), track(9, -1)]), [0, 1, -1])
        self.assertEqual(teams([track(1, 0), track(6, 1)]), [0, 1])
        self.assertEqual([k["team"] for k in pl.keep_teams([track(1, 1)], [])], [1])


class ReaderTest(unittest.TestCase):
    def test_reading_in_parts_only_reads_new_crops(self):
        reader, sizes = jersey.Reader(), []
        read = reader._read
        reader._read = lambda files: sizes.append(len(files)) or read(files)
        for _ in range(2):
            for i in range(20):
                reader.add(np.full((jersey.SIZE, jersey.SIZE, 3), 6 * i, np.uint8))
            out = reader.read()
        self.assertEqual((sizes, out.shape), ([20, 20], (40, 101)))
