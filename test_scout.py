import unittest
from unittest import mock

import numpy as np

import app
import pipeline as pl
import scout

HOOP = pl.HOOPS[0]


def track(id, team, path, end=10.0):
    return {"id": id, "team": team, "distance": 1.0, "points": [[round(n / 10, 3), *path(n / 10)] for n in range(round(end * 10) + 1)]}


def still(x, y):
    return lambda t: (x, y)


class LapseTest(unittest.TestCase):
    """攻撃は 1, 2、守備は 3, 4。1 がラインの外の正面でボールを持つ"""
    attack = {"team": 0, "t": 0.0, "end": 8.0}
    held = {"holds": [{"id": 1, "start": 0.0, "end": 8.0}], "moves": []}

    def find(self, two, four, three=(7.2, 7.5), one=(8.6, 7.5), possession=None, shots=(), half=True):
        paths = scout.paths_of([track(1, 0, still(*one)), track(2, 0, still(*two)), track(3, 1, still(*three)), track(4, 1, four if callable(four) else still(*four))])
        return [(x["kind"], x["id"], x["team"]) for x in scout.lapses(self.attack, possession or self.held, list(shots), paths, HOOP, half)]

    def test_guarded_is_fine(self):
        self.assertEqual(self.find((4, 2), (3.5, 3)), [])

    def test_open_player_near_the_ball(self):
        self.assertEqual(self.find((6, 2), (2, 9)), [("open", 2, 1)])

    def test_help_side_may_stay_away(self):
        # どちらも3.6m離れているが、ボールから遠い人へはパスの間に詰められる
        self.assertEqual(self.find((1.6, 1), (1.6, 4.6)), [])

    def test_open_lane(self):
        self.assertEqual(self.find((4, 2), (3.5, 3), one=(6.5, 7.5), three=(8, 7.5), half=False), [("lane", 1, 1)])

    def test_two_on_the_ball(self):
        self.assertEqual(self.find((6, 3), (8, 8.3)), [("double", 2, 1)])

    def test_not_before_clearing_in_3x3(self):
        place = dict(two=(4, 2), four=(3.5, 3), one=(5, 7.5), three=(6.5, 7.5))
        self.assertEqual(self.find(**place), [])
        self.assertEqual(self.find(**place, half=False), [("lane", 1, 1)])

    def test_dead_ball_and_lost_defender(self):
        self.assertEqual(self.find((6, 2), (2, 9), possession={"holds": [{"id": 1, "start": 0.0, "end": .5}], "moves": []}), [])
        paths = scout.paths_of([track(1, 0, still(8.6, 7.5)), track(2, 0, still(6, 2)), track(3, 1, still(7.2, 7.5)), track(4, 1, still(5, 2), end=1)])
        self.assertEqual(scout.lapses(self.attack, self.held, [], paths, HOOP, True), [])

    def test_open_shot_right_after_the_catch(self):
        shot = {"t": 5.0, "end": 5.8, "id": 2, "x": 1.6, "y": 1, "gap": 3.6, "mark": None, "guess": "made"}
        self.assertEqual(self.find((1.6, 1), (1.6, 4.6), shots=[shot]), [("open", 2, 1)])


class AfterScreenTest(unittest.TestCase):
    screen = {"t": 2.0, "end": 3.0, "by": 2, "for": 1, "on": 3}

    def find(self, by, four=(9, 1), moves=()):
        go = lambda a, b: lambda t: tuple(np.array(a) + (np.array(b) - a) * min(max((t - 3) / 1.5, 0), 1))
        paths = scout.paths_of([track(1, 0, still(6, 9)), track(2, 0, go((6, 7), by)), track(3, 1, still(6, 5)), track(4, 1, still(*four))])
        return scout.after_screen(self.screen, paths, HOOP, list(moves), [])

    def test_roll_pop_and_switch(self):
        self.assertEqual(self.find((3, 7.5))["kind"], "roll")
        self.assertEqual(self.find((9, 7))["kind"], "pop")
        self.assertIsNone(self.find((6, 7))["kind"])
        self.assertEqual([self.find((3, 7.5), f)["switch"] for f in ((9, 1), (5.5, 9))], [False, True])
        self.assertEqual(self.find((3, 7.5), moves=[{"kind": "pass", "from": 1, "to": 2, "t": 3.5, "end": 4}])["then"], "mate")


class SpotsTest(unittest.TestCase):
    def test_zone_sides_follow_the_shooter(self):
        # 左右はゴールに向かって見た向き。反対側のゴールでも同じ
        for hoop, turn in ((pl.HOOPS[0], lambda x, y: (x, y)), (pl.HOOPS[1], lambda x, y: (28 - x, 15 - y))):
            self.assertEqual([scout.zone(*turn(*p), hoop, 2, False) for p in ((2, 7), (6, 7.5), (3, 12), (3, 3))], ["ゴール下", "ミドル 正面", "ミドル 左", "ミドル 右"])
        self.assertEqual(scout.zone(9, 7.5, HOOP, 2, True), "ラインの外 正面")

    def test_counts_and_unknown(self):
        paths = scout.paths_of([track(1, 0, still(6, 7.5)), track(3, 1, still(5, 7.5))])
        shot = lambda t, guess: {"t": t, "id": 1, "x": 6, "y": 7.5, "points": 1, "mark": None, "guess": guess}
        a, b = scout.spots([shot(1, "made"), shot(2, "miss"), shot(3, None)], paths, pl.HOOPS, True)
        self.assertEqual([(r["name"], r["made"], r["tries"], r["points"]) for r in a], [("ミドル 正面", 1, 2, 1), ("相手が近い", 1, 2, 1)])
        self.assertEqual(b, [])


class SimilarTest(unittest.TestCase):
    def test_finds_the_same_play_and_its_mirror(self):
        rng = np.random.default_rng(0)
        play = [lambda t: (9 - t, 7.5 - t / 2), lambda t: (2 + t, 2 + t / 3), lambda t: (3 + t / 4, 13 - t)]
        other = [lambda t: (9, 7.5 + t / 2), lambda t: (8 - t, 12), lambda t: (8 - t / 2, 3)]
        runs = [(play, 1), (other, 1), (play, 1), (play, -1), (other, -1)]

        def move(who):
            def at(t):
                n = min(int(t // 10), len(runs) - 1)
                plan, side = runs[n]
                x, y = plan[(who + n) % 3](min(t - 10 * n, 7))  # 役は毎回入れ替わる
                return x + rng.normal(0, .2), 7.5 + side * (y - 7.5) + rng.normal(0, .2)
            return at
        tracks = [track(i, 0, move(i), end=49) for i in range(3)] + [track(9, 1, still(1, 1), end=49)]
        attacks = [{"team": 0, "t": 10.0 * n + (.5 if n == 2 else 0), "end": 10.0 * n + 8} for n in range(5)]
        got = scout.alike(3, tracks, [], attacks, pl.HOOPS, True)
        self.assertEqual([(x["t"], x["mirror"]) for x in got[:2]], sorted([(20.5, False), (30.0, True)], key=lambda q: next(x["gap"] for x in got if x["t"] == q[0])))
        self.assertLess(got[1]["gap"], .6)
        self.assertTrue(all(x["gap"] > 1.2 for x in got[2:]))
        with self.assertRaises(ValueError):
            scout.alike(99, tracks, [], attacks, pl.HOOPS, True)


class TagTest(unittest.TestCase):
    """名前と「違う」は結果と一緒に保存し、集計のたびに当てはめる"""
    def setUp(self):
        who = [(1, 0, 8.6, 7.5), (2, 0, 6, 2), (3, 1, 7.2, 7.5), (4, 1, 2, 9)]
        result = {"tracks": [track(i, team, still(x, y)) for i, team, x, y in who], "ball": [], "flights": []}
        found = {"holds": [{"id": 1, "start": 0.0, "end": 8.0}], "moves": [], "shooters": {}}
        for p in (mock.patch.object(pl.ball, "possession", lambda *a: dict(found)), mock.patch.object(app, "store", None), mock.patch.object(app, "history", []), mock.patch.object(app, "memo", None),
                  mock.patch.object(app, "latest", None), mock.patch.dict(app.project, {"result": result, "half": True})):
            p.start()
            self.addCleanup(p.stop)

    def test_name_hide_and_undo(self):
        names = lambda r: [a["name"] for a in r["attacks"]]
        self.assertEqual(names(app.edit(app.Edit(op="play", t=0, name=" 1番 "))), ["1番"])
        r = app.edit(app.Edit(op="play", t=0, name="2番"))
        self.assertEqual((names(r), len(r["result"]["plays"])), (["2番"], 1))
        self.assertEqual(names(app.edit(app.Edit(op="play", t=0, name=""))), [""])
        self.assertEqual(names(app.edit(app.Edit(op="undo"))), ["2番"])
        self.assertEqual(len(r["lapses"]), 1)
        self.assertEqual(app.edit(app.Edit(op="hide", kind="lapse", t=r["lapses"][0]["t"]))["lapses"], [])
        self.assertEqual(len(app.edit(app.Edit(op="undo"))["lapses"]), 1)
        with self.assertRaises(app.HTTPException):
            app.edit(app.Edit(op="play", t=99, name="1番"))


if __name__ == "__main__":
    unittest.main()
