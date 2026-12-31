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

    def test_holder_kept_while_still_in_reach(self):
        tracks = [track(1, 0, 2.0), track(3, 1, 3.5)]
        both = [[3.5, 5.0], [2.0, 5.0]]
        path = [[t / 10, 0, 0, .5, both if 20 <= t < 30 else [[2.0, 5.0]]] for t in range(50)]
        self.assertEqual([h["id"] for h in ball.possession(path, tracks)["holds"]], [1])


if __name__ == "__main__":
    unittest.main()
