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

    def test_flickering_duplicate_is_not_a_screener(self):
        mate = track(2, 0, lambda t: (6.2, 6.1))
        self.assertEqual(self.find({**mate, "points": mate["points"][::4]}, track(3, 1, chase)), [])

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


class AttackTest(unittest.TestCase):
    tracks = [track(id, team, lambda t: (1, 1)) for id, team in ((1, 0), (2, 0), (3, 1), (4, 1), (9, -1))]

    def find(self, holds, shots=(), moves=()):
        shots = [{"t": t, "end": t + .8, "id": id, "points": 2, "mark": None, "guess": guess} for t, id, guess in shots]
        found = {"holds": [{"id": id, "start": a, "end": b} for id, a, b in holds], "moves": [{"from": a, "to": b, "t": t, "end": t + .5, "kind": "pass"} for a, b, t in moves]}
        return [(a["team"], a["t"], a["result"], a["points"], a["passes"]) for a in tactics.attacks(self.tracks, found, shots, [])]

    def test_made_shot_ends_the_attack(self):
        got = self.find([(1, 0, 3), (2, 3.5, 5), (2, 6.5, 6.8), (3, 8, 12)], [(5, 2, "made")], [(1, 2, 3)])
        self.assertEqual(got, [(0, 0, "made", 2, 1), (1, 8, "stop", 0, 0)])

    def test_offensive_rebound_continues(self):
        got = self.find([(1, 0, 3), (2, 4.5, 6), (3, 8, 12)], [(3, 1, "miss"), (6, 2, None)])
        self.assertEqual(got, [(0, 0, "unknown", 0, 0), (1, 8, "stop", 0, 0)])

    def test_brief_defensive_rebound_splits_attacks(self):
        got = self.find([(1, 0, 3), (3, 4.5, 5.5), (1, 6.5, 10)], [(3, 1, "miss")])
        self.assertEqual(got, [(0, 0, "miss", 0, 0), (0, 6.5, "stop", 0, 0)])
        self.assertEqual(len(self.find([(1, 0, 3), (3, 4.5, 4.6), (1, 6.5, 10)], [(3, 1, "miss")])), 1)  # 触れただけ

    def test_quick_steal_that_is_lost_again_is_an_attack(self):
        holds = [(1, 0, 6), (3, 6.3, 7.7), (1, 8.5, 12)]
        self.assertEqual(len(self.find(holds)), 1)  # 立ったままなら、再開前に渡しただけ
        still = self.tracks
        self.tracks = [{"id": id, "team": team, "points": [[n / 10, 1, 1 + run * max(0, n / 10 - 6)] for n in range(121)]} for id, team, run in ((1, 0, 0), (3, 1, 2))]
        self.addCleanup(setattr, self, "tracks", still)
        self.assertEqual([a[:3] for a in self.find(holds)], [(0, 0, "lost"), (1, 6.3, "lost"), (0, 8.5, "stop")])

    def test_check_ball_is_not_an_attack(self):
        # 3は守る側。再開のため1へ渡す
        self.assertEqual(self.find([(3, 0, 1.5), (1, 2, 6), (3, 7, 10)]), [(0, 2, "lost", 0, 0), (1, 7, "stop", 0, 0)])

    def test_links(self):
        moves = [{"from": a, "to": b, "kind": k} for a, b, k in ((1, 2, "pass"), (2, 1, "pass"), (1, 2, "pass"), (2, 3, "turnover"))]
        self.assertEqual(tactics.links(moves), [[1, 2, 2], [2, 1, 1]])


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

    def test_free_throw_gives_a_point_but_is_not_a_field_goal(self):
        s = tactics.stats(self.tracks, self.possession, [{**self.shot(None, "made")[0], "points": 1, "free": True}], [])
        self.assertEqual([s["players"]["2"][k] for k in ("points", "made", "tries", "free_made", "free_tries", "rate", "worth")], [1, 0, 0, 1, 1, None, None])
        self.assertEqual(s["players"]["1"]["assists"], 0)

    def test_percentages_and_which_side_rebounded(self):
        shots = [{"t": 3.5, "end": 4.2, "id": 2, "points": 2, "far": True, "mark": None, "guess": "miss"},
                 {"t": 7.0, "end": 7.6, "id": 2, "points": 1, "far": False, "mark": None, "guess": "made"},
                 {"t": 9.0, "end": 9.6, "id": 2, "points": 1, "far": False, "mark": None, "guess": None}]
        s = tactics.stats(self.tracks, self.possession, shots, [])
        self.assertEqual([s["players"]["2"][k] for k in ("rate", "near_rate", "far_rate", "worth")], [50.0, 100.0, 0.0, 0.5])
        self.assertEqual([s["players"]["3"][k] for k in ("rebounds", "offensive", "defensive", "rate", "worth")], [1, 0, 1, None, None])
        self.assertEqual([t["offensive_rate"] for t in s["teams"]], [0.0, None])
        self.assertEqual(s["teams"][1]["defensive_rate"], 100.0)

    def test_tipped_ball_is_not_a_rebound(self):
        shot = self.shot(None, "miss")[0]
        holds = [{"id": 1, "start": 4.4, "end": 4.5}, {"id": 3, "start": 5, "end": 6}]
        self.assertEqual(tactics.rebounder(shot, None, holds)["id"], 3)
        self.assertIsNone(tactics.rebounder(shot, {"t": 4.8}, holds))  # その前に打ち直した

    def test_turnover_needs_a_rival_who_runs_off(self):
        attack = lambda team, t, end, result: {"team": team, "t": t, "end": end, "result": result}
        holds = {"holds": [{"id": 1, "start": 0, "end": 7}, {"id": 2, "start": 7.3, "end": 12}], "moves": []}
        attacks = [attack(0, 0, 7, "lost"), attack(1, 7.3, 12, "miss")]
        path = lambda id, team, at: {"id": id, "team": team, "points": [[n / 10, *at(n / 10)] for n in range(130)]}
        runner = lambda speed: [path(1, 0, lambda t: (8, 7)), path(2, 1, lambda t: (7, 7 - max(0, t - 7) * speed))]
        self.assertEqual(tactics.losses(runner(2.0), holds, attacks), [(1, 2, 7)])
        self.assertEqual(tactics.losses(runner(0.1), holds, attacks), [])  # 立ったまま渡すチェックボール
        self.assertEqual(tactics.losses(runner(2.0), holds, [attack(0, 4, 7, "lost"), attacks[1]]), [])

    def test_fast_ignores_a_single_jump(self):
        points = [[n / 10, n * .2 + (3 if n == 500 else 0), 0] for n in range(1000)]
        self.assertAlmostEqual(tactics.fastest(points), 2.0, delta=.1)


if __name__ == "__main__":
    unittest.main()
