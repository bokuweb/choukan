import unittest

import ball


def box(x, y, s=0.4, r=8):
    return (x - r, y - r, x + r, y + r, s)


def track(id, team, x):
    return {"id": id, "team": team, "points": [[t / 10, x, 5.0] for t in range(0, 101)]}


class BallTest(unittest.TestCase):
    def test_static_false_positive_loses_to_weaker_moving_ball(self):
        frames = [(t / 10, [box(700, 200, 0.6), box(100 + 12 * t, 400, 0.2)]) for t in range(40)]
        path = ball.find_path(ball.drop_static(frames, 1280), 1280)
        self.assertEqual(len(path), 40)
        self.assertTrue(all(p[2] == 400 for p in path))

    def test_path_ignores_impossible_jump_and_bridges_gap(self):
        frames = [(t / 10, [] if 10 <= t < 15 else [box(100 + 12 * t, 400, 0.3)]) for t in range(30)]
        frames[20][1].insert(0, box(1200, 100, 0.9))
        path = ball.find_path(frames, 1280)
        self.assertGreaterEqual(len(path), 24)  # 強い誤検出が重なった1コマは落ちてもよい
        self.assertTrue(all(p[2] == 400 for p in path))

    def test_no_candidates(self):
        self.assertEqual(ball.locate([(0, [])], [[]], [[]], 1280), [])

    def test_within_reach(self):
        people = [(0, 0, 40, 100), (100, 0, 140, 100)]
        self.assertEqual(ball.within_reach(150, 50, people), [1])
        self.assertEqual(ball.within_reach(70, 50, [(0, 0, 40, 100)]), [])

    def test_possession_pass_turnover_and_passer_by(self):
        tracks = [track(1, 0, 2.0), track(2, 0, 8.0), track(3, 1, 14.0)]
        hold = lambda a, b, x: [[t / 10, 0, 0, .5, [[x, 5.0]]] for t in range(a, b)]
        air = [[t / 10, 0, 0, .5, []] for t in range(20, 25)]
        path = hold(0, 20, 2.0) + air + hold(25, 26, 14.0) + hold(27, 50, 8.0) + hold(55, 80, 14.0)
        out = ball.possession(path, tracks)
        self.assertEqual([h["id"] for h in out["holds"]], [1, 2, 3])
        self.assertEqual([m["kind"] for m in out["moves"]], ["pass", "turnover"])
        tracks[2]["team"] = -1  # 除外した人は保持者にならない
        self.assertEqual([h["id"] for h in ball.possession(path, tracks)["holds"]], [1, 2])

    def test_ball_flying_past_a_player_is_one_pass(self):
        runs = [[1, 0, 2], [2, 2.5, 2.5], [3, 2.6, 5]]
        ids = lambda runs, flights=(): [r[0] for r in ball.passed_by(runs, flights)]
        self.assertEqual(ids(runs), [1, 3])
        self.assertEqual(ids([[1, 0, 2], [2, 2.5, 2.9], [3, 3.0, 5]]), [1, 2, 3])  # 受けてから渡した
        self.assertEqual(ids([[1, 0, 2], [2, 2.5, 2.5], [3, 3.2, 5]]), [1, 2, 3])  # 触れてから次まで間がある
        self.assertEqual(ids(runs, [{"start": 2.5, "end": 3.0, "hoop": 0}]), [1, 2, 3])  # 受けてすぐ打った

    def test_shooter_is_on_the_side_that_had_the_ball(self):
        track = lambda id, team, x: {"id": id, "team": team, "points": [[t / 10, x, 5.0] for t in range(60)]}
        tracks = [track(1, 0, 4.0), track(2, 1, 5.0), track(3, 0, 9.0)]
        held = [[t / 10, 0, 0, 1, [[4.0, 5.0]]] for t in range(20)]
        shot = lambda spot: [{"start": 2.2, "end": 3.0, "hoop": 0, "from": [[spot, 5.0]], "to": [], "by": [[2.2, spot, 5.0]]}]
        shooter = lambda spot: ball.possession(held, tracks, shot(spot))["shooters"][2.2]
        self.assertEqual(shooter(5.0), 1)   # 重なって守る人の方が近く見えた
        self.assertEqual(shooter(20.0), 1)  # 後ろの観客が最も近く見えた
        self.assertEqual(shooter(9.0), 3)   # 味方が受けてすぐ打った
        tracks[1] = track(2, 1, 7.0)
        self.assertEqual(shooter(7.0), 2)   # 離れた相手が打ったなら、奪ったとみなす

    def test_jumping_shooter_projects_away_from_the_track(self):
        tracks = [track(1, 0, 4.0), track(2, 1, 9.0)]
        shot = lambda x, air: [{"start": 2.2, "end": 3.0, "hoop": 0, "from": [], "to": [], "by": [[2.2, x, 5.0, air]]}]
        shooter = lambda *spot: ball.possession([], tracks, shot(*spot))["shooters"][2.2]
        self.assertEqual(shooter(2.0, True), 1)
        self.assertIsNone(shooter(2.0, False))  # 立っている観客
        self.assertIsNone(shooter(6.4, True))   # 2人のどちらか決められない
        self.assertIsNone(shooter(0.5, True))   # 遠すぎる

    def test_holder_kept_while_still_in_reach(self):
        tracks = [track(1, 0, 2.0), track(3, 1, 3.5)]
        both = [[3.5, 5.0], [2.0, 5.0]]
        path = [[t / 10, 0, 0, .5, both if 20 <= t < 30 else [[2.0, 5.0]]] for t in range(50)]
        self.assertEqual([h["id"] for h in ball.possession(path, tracks)["holds"]], [1])

    def holders(self, path, tracks, flights=()):
        return [h["id"] for h in ball.possession(path, tracks, flights)["holds"]]

    def test_referee_holding_the_ball_is_not_a_player(self):
        tracks = [{"id": 1, "team": 0, "points": [[t / 10, 5, 5] for t in range(40)]}]
        path = [[t / 10, 0, 0, .9, [[8, 8, .01], [5, 5, .2]]] for t in range(40)]
        self.assertEqual(self.holders(path, tracks), [])

    def test_guard_brushing_the_ball_does_not_take_it(self):
        tracks = [{"id": i, "team": i - 1, "points": [[t / 10, 5 + i * 2, 5] for t in range(60)]} for i in (1, 2)]
        near = lambda t: [[9, 5, .02], [7, 5, .1]] if 28 <= t <= 30 else [[7, 5, .03], [9, 5, .3]]
        self.assertEqual(self.holders([[t / 10, 0, 0, .9, near(t)] for t in range(60)], tracks), [1])

    def test_nobody_holds_a_shot_or_its_bounce(self):
        tracks = [{"id": i, "team": i - 1, "points": [[t / 10, 5 + i * 2, 5] for t in range(60)]} for i in (1, 2)]
        path = [[t / 10, 0, 0, .9, [[7, 5, .02]] if t < 20 else [[9, 5, .02]]] for t in range(60) if t <= 20 or t >= 40]
        fly = lambda a, b, hoop, frm, to: {"start": a, "end": b, "hoop": hoop, "from": frm, "to": to, "path": []}
        holds = ball.possession(path, tracks, [fly(2.0, 3.0, 0, [[7, 5]], []), fly(3.0, 3.9, None, [[9, 5]], [[9, 5]])])["holds"]
        self.assertEqual([h["id"] for h in holds], [1, 2])
        self.assertGreaterEqual(holds[1]["start"], 3.9)

    def test_old_saves_without_distances_still_work(self):
        tracks = [{"id": 1, "team": 0, "points": [[t / 10, 5, 5] for t in range(40)]}]
        self.assertEqual(self.holders([[t / 10, 0, 0, .9, [[5, 5]]] for t in range(40)], tracks), [1])


if __name__ == "__main__":
    unittest.main()
