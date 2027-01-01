import tempfile
import unittest
from pathlib import Path
from unittest import mock

import av
import numpy as np

import app
import pipeline as pl
import reel
import report
import scout

HOOP = pl.HOOPS[0]


def track(id, team, path, end=12.0):
    return {"id": id, "team": team, "distance": 1.0, "points": [[round(n / 10, 3), *path(n / 10)] for n in range(round(end * 10) + 1)]}


def still(x, y):
    return lambda t: (x, y)


def go(a, b, start, end):
    return lambda t: tuple(np.array(a) + (np.array(b) - a) * min(max((t - start) / (end - start), 0), 1))


def shot(t, id, x, y, guess="made", points=2):
    return {"t": t, "end": t + .8, "id": id, "x": x, "y": y, "points": points, "mark": None, "guess": guess}


class DriveTest(unittest.TestCase):
    attack = {"team": 0, "t": 0.0, "end": 8.0}

    def find(self, path, others=(), hoop=HOOP, moves=(), shots=()):
        paths = scout.paths_of([track(1, 0, path), *others])
        return report.drives(self.attack, {"holds": [{"id": 1, "start": 0.0, "end": 5.0}], "moves": list(moves)}, list(shots), paths, hoop)

    def test_sides_agree_with_the_shot_places(self):
        # 正面から、ゴールに向かって左へふくらんで入る。打った場所の「左」と同じ側になる
        for hoop, flip in ((HOOP, 1), (pl.HOOPS[1], -1)):
            for side, s in (("left", 1), ("right", -1)):
                way = lambda t: (hoop[0] + flip * (7 - 2.4 * min(t, 2.0)), 7.5 + flip * s * 1.5 * min(t, 2.0) / 2)
                d, = self.find(way, hoop=hoop)
                self.assertEqual((d["side"], d["lane"]), (side, None))
                self.assertEqual(scout.zone(hoop[0] + flip * 1, 7.5 + flip * s * 5, hoop, 2, False)[-1], "左" if side == "left" else "右")

    def test_middle_and_baseline(self):
        for end, lane in (((4, 7.5), "middle"), ((1.5, 10), "base")):  # 左45度から
            d, = self.find(go((6.5, 12), end, 1, 2.5))
            self.assertEqual(d["lane"], lane)

    def test_help_kick_and_finish(self):
        near = [track(8, 1, still(6, 7.5)), track(9, 1, still(3.5, 8))]
        d, = self.find(go((7.5, 7.5), (3, 7.5), 1, 2.5), near, moves=[{"t": 2.9, "end": 3.2, "from": 1, "to": 2, "kind": "pass"}])
        self.assertEqual((d["side"], d["paint"], d["help"], d["kick"], d["finish"]), (None, True, True, True, False))
        d, = self.find(go((7.5, 7.5), (3, 7.5), 1, 2.5), near[:1], shots=[shot(2.8, 1, 3, 7.5)])
        self.assertEqual((d["help"], d["kick"], d["finish"]), (False, False, True))

    def test_walking_or_stopping_outside_is_not_a_drive(self):
        self.assertEqual(self.find(go((8, 7.5), (4, 7.5), 0, 5)), [])
        self.assertEqual(self.find(go((13, 7.5), (8, 7.5), 1, 2.5)), [])


class KindTest(unittest.TestCase):
    """1 が 2 へ渡し、2 が終わらせる"""
    def find(self, two, shots, holds=None, moves=None, screens=(), half=True, one=(8, 3), end=8.0, result="made", start=0.0, fixed=()):
        paths = scout.paths_of([track(1, 0, still(*one)), track(2, 0, two), track(3, 1, still(1, 1))])
        moves = [{"t": 3.0, "end": 3.5, "from": 1, "to": 2, "kind": "pass"}] if moves is None else moves
        possession = {"holds": holds or [{"id": 1, "start": 0.0, "end": 3.0}, {"id": 2, "start": 3.5, "end": shots[-1]["t"] if shots else 6.0}], "moves": moves}
        a = {"team": 0, "t": start, "end": end, "result": result}
        report.study([a], possession, shots, list(screens), paths, lambda a: HOOP, list(fixed), half)
        return a["type"], a["who"], [s["style"] for s in shots]

    def test_spot_up_and_isolation(self):
        self.assertEqual(self.find(still(8, 11), [shot(4.5, 2, 8, 11)]), ("スポットアップ", 2, ["catch"]))
        self.assertEqual(self.find(go((8, 11), (6, 9), 4, 7), [shot(7.5, 2, 6, 9)]), ("1対1", 2, ["dribble"]))

    def test_cut_drive_and_handoff(self):
        self.assertEqual(self.find(go((7, 12), (2.5, 8), 2, 3.5), [shot(4.0, 2, 2.5, 8)]), ("カット", 2, ["rim"]))
        self.assertEqual(self.find(go((7, 11), (2.5, 8), 5, 6.5), [shot(6.8, 2, 2.5, 8)])[0], "ドライブ")
        self.assertEqual(self.find(still(8, 4), [shot(4.5, 2, 8, 4)])[0], "ハンドオフ")

    def test_pick_and_roll(self):
        used = {"t": 4.0, "end": 4.5, "by": 1, "for": 2}
        self.assertEqual(self.find(go((8, 11), (6, 9), 4, 6), [shot(6.5, 2, 6, 9)], screens=[used])[0], "P&R ハンドラー")
        rolled = {"t": 2.0, "end": 2.5, "by": 2, "for": 1}
        self.assertEqual(self.find(still(3, 8), [shot(4.0, 2, 3, 8)], screens=[rolled])[0], "P&R ロールマン")
        self.assertEqual(self.find(still(3, 8), [shot(4.0, 2, 3, 8)], screens=[{**rolled, "t": 5.0, "end": 5.5}])[0], "インサイド")

    def test_standing_still_is_a_spot_up_even_after_a_pause(self):
        self.assertEqual(self.find(still(8, 11), [shot(6.3, 2, 8, 11)])[0], "スポットアップ")
        self.assertEqual(self.find(still(8, 11), [shot(7.9, 2, 8, 11)])[0], "1対1")

    def test_pass_touched_by_a_defender_or_missing_from_the_list(self):
        touched = [{"t": 3.0, "end": 3.2, "from": 1, "to": 3, "kind": "turn"}, {"t": 3.3, "end": 3.5, "from": 3, "to": 2, "kind": "turn"}]
        self.assertEqual(self.find(still(8, 11), [shot(4.5, 2, 8, 11)], moves=touched)[0], "スポットアップ")
        self.assertEqual(self.find(still(8, 11), [shot(4.5, 2, 8, 11)], moves=[])[0], "スポットアップ")

    def test_free_throw(self):
        self.assertEqual(self.find(still(5.8, 7.5), [{**shot(4.5, 2, 5.8, 7.5), "free": True}])[0], "フリースロー")

    def test_second_chance(self):
        self.assertEqual(self.find(still(3, 8), [shot(4.0, 2, 3, 8, "miss"), shot(6.0, 2, 3, 8)])[0], "オフェンスリバウンド")

    def test_transition_only_on_a_full_court(self):
        run = dict(two=go((24, 7.5), (3, 7.5), 0, 5), shots=[shot(5.0, 2, 3, 7.5)], holds=[{"id": 2, "start": 0.0, "end": 5.0}], moves=[], end=6.0)
        self.assertEqual(self.find(**run, half=False)[0], "トランジション")
        self.assertNotEqual(self.find(**run, half=True)[0], "トランジション")

    def test_lost_ball_and_manual_type(self):
        self.assertEqual(self.find(still(8, 11), [], result="lost")[:2], ("その他", 2))
        self.assertEqual(self.find(still(8, 11), [shot(4.5, 2, 8, 11)], fixed=[{"t": 4, "type": "カット"}])[0], "カット")


class LossTest(unittest.TestCase):
    def test_table_counts_the_same_losses_as_the_player_stats(self):
        """走って奪われた攻撃は失ったと数え、立ったまま渡したチェックボールは数えない"""
        for far, gone in ((6, [1, 3]), (0.1, None)):
            tracks = [track(1, 0, still(6, 7.5)), track(3, 1, go((6.5, 7.5), (6.5 + far, 7.5), 5, 7))]
            possession = {"holds": [{"id": 1, "start": 0.0, "end": 5.0}, {"id": 3, "start": 5.2, "end": 11.0}], "moves": []}
            attacks = pl.tactics.attacks(tracks, possession, [], [])
            scout.study(tracks, possession, [], [], attacks, [], [], pl.HOOPS, True)
            self.assertEqual([a["gone"] for a in attacks], [gone, None])


class EditTest(unittest.TestCase):
    def setUp(self):
        result = {"tracks": [track(1, 0, still(8, 7.5)), track(3, 1, still(7, 7.5))], "ball": [], "flights": []}
        found = {"holds": [{"id": 1, "start": 0.0, "end": 8.0}], "moves": [], "shooters": {}}
        for p in (mock.patch.object(pl.ball, "possession", lambda *a: dict(found)), mock.patch.object(app, "store", None), mock.patch.object(app, "history", []), mock.patch.object(app, "memo", None),
                  mock.patch.object(app, "latest", None), mock.patch.dict(app.project, {"result": result, "half": True})):
            p.start()
            self.addCleanup(p.stop)

    def test_type_can_be_fixed_and_returned(self):
        kind = lambda r: (r["attacks"][0]["type"], r["attacks"][0]["fixed"])
        self.assertEqual(kind(app.edit(app.Edit(op="type", t=1, name="カット"))), ("カット", True))
        r = app.edit(app.Edit(op="type", t=1, name="ドライブ"))
        self.assertEqual((kind(r), len(r["result"]["types"])), (("ドライブ", True), 1))
        self.assertEqual(kind(app.edit(app.Edit(op="type", t=1, name=""))), ("その他", False))
        self.assertEqual(kind(app.edit(app.Edit(op="undo"))), ("ドライブ", True))
        for bad in (dict(t=1, name="ない種類"), dict(t=99, name="カット")):
            with self.assertRaises(app.HTTPException):
                app.edit(app.Edit(op="type", **bad))

    def test_periods(self):
        for t in (600, 300):
            r = app.edit(app.Edit(op="period", t=t))
        self.assertEqual(r["result"]["periods"], [300, 600])
        self.assertEqual(app.edit(app.Edit(op="period", t=600))["result"]["periods"], [300])
        with self.assertRaises(app.HTTPException):
            app.edit(app.Edit(op="period", t=0))


class ReelTest(unittest.TestCase):
    def test_joins_only_the_chosen_scenes(self):
        with tempfile.TemporaryDirectory() as folder:
            src, out = Path(folder) / "in.mp4", Path(folder) / "out.mp4"
            with av.open(str(src), "w") as f:
                s = f.add_stream("libx264", rate=60)
                s.width, s.height, s.pix_fmt = 320, 180, "yuv420p"
                for i in range(600):  # 1秒ごとに明るくなる
                    f.mux(s.encode(av.VideoFrame.from_ndarray(np.full((180, 320, 3), 20 * (i // 60), np.uint8), format="bgr24")))
                f.mux(s.encode())
            self.assertAlmostEqual(reel.cut(src, [(2.0, 3.0), (7.0, 9.0)], out), 3.0, delta=.1)
            with av.open(str(out)) as f:
                light = [x.to_ndarray(format="gray").mean() for x in f.decode(video=0)]
            self.assertAlmostEqual(len(light) / 30, 3.0, delta=.1)
            self.assertTrue(light[5] < light[45] < light[80])
            with self.assertRaises(ValueError):
                reel.cut(src, [(50, 51)], out)


if __name__ == "__main__":
    unittest.main()
