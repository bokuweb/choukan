import unittest

import tactics


def track(id, team, path, end=6.0):
    """path: 時刻 -> (x, y)"""
    return {"id": id, "team": team, "distance": 10.0, "points": [[round(n / 10, 3), *path(n / 10)] for n in range(round(end * 10) + 1)]}


def dribble(t):  # 2秒から右へ 3m/秒で抜ける
    return 5 + 3 * max(0, min(t, 4) - 2), 7.0


def chase(t):  # 守る人は壁に止められて遅れる
    return 5.2 + 1.0 * max(0, min(t, 4) - 2.6), 6.0


HOLD = [{"id": 1, "start": 0.0, "end": 5.0}]


class ScreenTest(unittest.TestCase):
    def find(self, *others, holds=HOLD):
        return tactics.screens([track(1, 0, dribble), *others], holds)

    def test_on_ball_screen(self):
        found = self.find(track(2, 0, lambda t: (6.2, 6.1)), track(3, 1, chase))
        self.assertEqual([(s["by"], s["for"], s["on"]) for s in found], [(2, 1, 3)])

    def test_not_a_screen(self):
        rival = track(3, 1, chase)
        self.assertEqual(self.find(track(2, 0, lambda t: (6.2 + 2 * t, 6.1)), rival), [])  # 止まっていない
        self.assertEqual(self.find(track(2, 0, lambda t: (3.9, 6.0)), rival), [])          # 抜ける側にいない
        self.assertEqual(self.find(track(2, 1, lambda t: (6.2, 6.1)), rival), [])          # 相手チーム
        self.assertEqual(self.find(track(2, 0, lambda t: (6.2, 6.1)), rival, holds=[]), [])  # 誰も持っていない

    def test_rebound_scramble_is_not_a_screen(self):
        players = [track(1, 0, dribble), track(2, 0, lambda t: (6.2, 6.1)), track(3, 1, chase)]
        self.assertEqual(tactics.screens(players, HOLD, [{"t": 0.5, "end": 1.0}]), [])

    def test_defender_goes_around_without_touching(self):
        mate = track(2, 0, lambda t: (6.5, 8.0))
        around = track(3, 1, lambda t: (5.2 + .5 * max(0, min(t, 4) - 2.2), 5.8))
        self.assertEqual([(s["by"], s["for"], s["on"]) for s in self.find(mate, around)], [(2, 1, 3)])
        follows = track(3, 1, lambda t: (dribble(t)[0] - .2, 5.8))
        self.assertEqual(self.find(mate, follows), [])                                           # 遅れずに付いていった
        self.assertEqual(self.find(mate, around, holds=[{"id": 1, "start": 1.8, "end": 5.0}]), [])  # 受けた直後

    def test_holder_who_stays_is_not_using_a_screen(self):
        still = [track(1, 0, lambda t: (5, 7)), track(2, 0, lambda t: (6.2, 6.1)), track(3, 1, lambda t: (5.2, 6.0))]
        self.assertEqual(tactics.screens(still, HOLD), [])


class StatsTest(unittest.TestCase):
    tracks = [track(id, team, lambda t: (1, 1)) for id, team in ((1, 0), (2, 0), (3, 1), (9, -1))]
    possession = {"holds": [{"id": 1, "start": 0, "end": 2}, {"id": 2, "start": 2.5, "end": 3.5}, {"id": 3, "start": 5, "end": 6}],
                  "moves": [{"from": 1, "to": 2, "t": 2, "end": 2.5, "kind": "pass"}]}

    def shot(self, mark, guess):
        return [{"t": 3.5, "end": 4.2, "id": 2, "points": 2, "mark": mark, "guess": guess}]

    def test_made_gives_points_and_assist(self):
        s = tactics.stats(self.tracks, self.possession, self.shot(None, "made"), [])
        self.assertEqual([s["players"]["2"][k] for k in ("points", "made", "tries", "auto")], [2, 1, 1, 1])
        self.assertEqual((s["players"]["1"]["assists"], s["players"]["1"]["passes"]), (1, 1))
        self.assertEqual(s["players"]["3"]["rebounds"], 0)
        self.assertEqual([t["points"] for t in s["teams"]], [2, 0])
        self.assertNotIn("9", s["players"])

    def test_manual_mark_wins_over_guess(self):
        s = tactics.stats(self.tracks, self.possession, self.shot("miss", "made"), [])
        self.assertEqual([s["players"]["2"][k] for k in ("points", "made", "tries", "auto")], [0, 0, 1, 0])
        self.assertEqual((s["players"]["1"]["assists"], s["players"]["3"]["rebounds"]), (0, 1))

    def test_unknown_result_is_counted_apart(self):
        s = tactics.stats(self.tracks, self.possession, self.shot(None, None), [])
        self.assertEqual([s["players"]["2"][k] for k in ("points", "tries", "unknown")], [0, 1, 1])
        self.assertEqual(s["players"]["3"]["rebounds"], 0)


if __name__ == "__main__":
    unittest.main()
