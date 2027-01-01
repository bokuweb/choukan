import math
import unittest

import cv2
import numpy as np

import ball
import flight
import pipeline as pl

SIZE = 11.0
METER = SIZE / flight.BALL
RIM = (724, 232, 10, 0)
SHOOTER = (480, 330, 510, 420)


def arc(x0, y0, vx, vy, t0=1.0, n=20, step=.05):
    """vx, vy: m/秒 (vyは上向き)"""
    return [(t0 + i * step, x0 + vx * METER * i * step, y0 - (vy * i * step - 4.9 * (i * step) ** 2) * METER) for i in range(n)]


def toward(x0, y0, x1, y1, seconds, **k):
    return arc(x0, y0, (x1 - x0) / METER / seconds, (y0 - y1) / METER / seconds + 4.9 * seconds, **k)


def run(blobs, people=(SHOOTER,), nets=None):
    times = [i / 10 for i in range(60)]
    return flight.flights(sorted(blobs), times, [list(people)] * 60, [[(4.0, 7.0 + i) for i in range(len(people))]] * 60, [RIM], SIZE, nets)


def nets(shaking, end=6.0):
    """shaking の間だけネットの部分にボールが見える映像"""
    n = flight.Nets([RIM], 1)
    for i in range(round(end * 30)):
        frame = np.full((400, 900, 3), 120, np.uint8)
        if shaking[0] <= i / 30 <= shaking[1]:
            cv2.circle(frame, (724, 245), 6, (40, 140, 230), -1)
        n.add(i / 30, frame)
    return n


class FlightTest(unittest.TestCase):
    def test_shot_reaches_rim(self):
        self.assertEqual([f["hoop"] for f in run(toward(500, 320, 724, 232, 1.0, n=18))], [0])

    def test_long_shot_split_in_two_arcs_starts_at_release(self):
        # 遠くからのシュートは空気抵抗と遠近で減速して見え、リングの手前で放物線が2つに分かれる(実際の映像の動き)
        place = lambda t: (RIM[0] + (6.38 - 6.6 * t + t ** 2) * METER, RIM[1] - (-.75 + 8.6 * t - 7.5 * t ** 2 + 1.05 * t ** 3) * METER)
        shot = [(1 + i / 30, *place(i / 30)) for i in range(40)]
        x, y = shot[0][1:]
        found = run(shot, ((x - 15, y + 5, x + 15, y + 95),))
        self.assertEqual(len(found), 2)
        self.assertEqual([f["start"] for f in found if f["hoop"] is not None], [1.0])

    def test_pass_crossing_in_front_of_rim_is_not_shot(self):
        catcher = (930, 250, 970, 400)
        found = run(toward(500, 320, 948, 260, 1.4, n=29), (SHOOTER, catcher))
        self.assertLess(min(math.dist(p[1:], RIM[:2]) for f in found for p in f["path"]), 1.2 * METER)
        self.assertEqual([(f["hoop"], f["to"]) for f in found], [(None, [[4.0, 8.0]])])

    def test_rebound_without_shooter_is_not_shot(self):
        self.assertEqual([f["hoop"] for f in run(arc(730, 200, .5, 4, n=16))], [None])

    def test_layup_rolling_on_rim(self):
        # 短い放物線のあと、リングの上をゆっくり転がる
        up = toward(670, 290, 712, 218, .5, n=10)
        t, x, y = up[-1]
        roll = [(t + .05 * i, x + i, y + .8 * i) for i in range(1, 14)]
        found = run(up + roll, ((640, 300, 680, 420),))
        self.assertEqual([f["hoop"] for f in found], [0])
        self.assertLess(found[0]["end"], roll[-1][0])

    def test_jumper_is_told_from_a_standing_spectator(self):
        still, before, air = (300, 300, 340, 400), (420, 380, 470, 500), (480, 325, 510, 400)
        jumped = lambda box: flight.jumped(1.0, box, [.5, 1.0], [[still, before], [still, air]])
        self.assertEqual((jumped(air), jumped(still)), (True, False))
        self.assertFalse(flight.jumped(1.0, air, [1.0], [[air]]))  # 映像の始まりで、前の様子が分からない

    def test_shooter_is_under_the_ball_not_the_nearest_body(self):
        # 守る人(右)の箱の中にボールが入っていても、上端に近い打った人(左)を選ぶ
        shooter, defender = (470, 325, 500, 420), (495, 270, 535, 425)
        by = flight.release(1.0, 500, 320, [1.0], [[defender, shooter]], [[(4.0, 7.0), (4.0, 8.0)]], METER)
        self.assertEqual(by, [[1.0, 4.0, 8.0, False]])
        f = {"start": 1.0, "end": 1.5, "hoop": 0, "from": [[4.0, 7.0], [4.0, 8.0]], "to": [], "path": [], "by": by}
        tracks = [{"id": i, "team": i, "points": [[t / 10, 4.0, 7.0 + (1 - i)] for t in range(60)]} for i in (0, 1)]
        self.assertEqual(ball.possession([], tracks, [f])["shooters"], {f["start"]: 0})

    def test_outcome_needs_evidence(self):
        shot = toward(500, 320, 724, 232, 1.0, n=20)
        t = shot[-1][0]
        net = [(t + .3 + .05 * i, 724, 252 + 9 * i) for i in range(6)]
        away = arc(724, 222, 1.5, 3, t0=t + .05, n=16)
        self.assertEqual(run(shot + net)[0]["guess"], "made")
        self.assertEqual(run(shot + away)[0]["guess"], "miss")
        beside = arc(724, 222, .4, 4.5, t0=t + .05, n=22)  # 高く弾んで輪のすぐ外へ落ちる
        self.assertEqual(run(shot + beside)[0]["guess"], "miss")
        self.assertIsNone(run(shot)[0]["guess"])  # 見失ったときは決めつけない

    def test_short_shot_under_the_rim(self):
        near = (690, 270, 720, 360)
        tip = [(1.0 + i / 30, 712 + i, 236 - 3 * i if i < 4 else 224 + 2 * i) for i in range(8)]  # 弧とは言えない短い動き
        found = run(tip, people=(near,))
        self.assertEqual([f["hoop"] for f in found], [0])
        self.assertEqual([f["hoop"] for f in run([(t, x, y + 40) for t, x, y in tip], people=(near,)) if f["hoop"] is not None], [])  # リングより低い
        shot = toward(500, 320, 724, 232, 1)
        late = [(t + 2.0, x, y) for t, x, y in tip]
        self.assertEqual(sum(f["hoop"] is not None for f in run(shot + late, people=(SHOOTER, near))), 1)  # こぼれ球

    def test_net_decides_when_the_ball_is_lost(self):
        shot = toward(500, 320, 724, 232, 1)
        end = run(shot)[0]["end"]
        guess = lambda *a, extra=(), **k: run(shot + list(extra), nets=nets(*a, **k))[0]["guess"]
        self.assertEqual(guess((end + .1, end + .5)), "made")
        self.assertEqual(guess((9, 9)), "miss")                          # 揺れなかった
        self.assertIsNone(guess((end + .1, end + .27)))                  # 手前を横切っただけかもしれない
        self.assertIsNone(guess((9, 9), end=end + .5))                   # 見届ける前に映像が終わった
        away = arc(724, 226, 2.5, 1, t0=2.1, n=14)
        self.assertEqual(guess((end + .4, end + .8), extra=away), "made")  # 弾んでから入った

    def test_player_box_containing_rim_is_ignored(self):
        shot, goal = toward(500, 320, 724, 232, 1.0, n=20), (690, 200, 760, 300)
        self.assertEqual(run(shot, (SHOOTER, goal))[0]["path"][-1][0], round(shot[-1][0], 3))

    def test_straight_and_random_motion_ignored(self):
        self.assertEqual(run([(1 + i * .05, 500 + 10 * i, 300) for i in range(20)]), [])
        r = np.random.default_rng(0)
        self.assertEqual(run([(i * .05, *r.uniform(0, 700, 2)) for i in range(100)]), [])

    def test_points_and_marks(self):
        def shot(x, y, hoop=0, **m):
            f = {"start": 1.0, "end": 1.5, "hoop": hoop, "from": [[x, y]], "to": [], "path": []}
            return flight.shots([f], [], m, pl.HOOPS, {})
        for x, y, hoop, points in ((3, 7, 0, 2), (8.5, 7.5, 0, 3), (1, .5, 0, 3), (1, 1.2, 0, 2), (27, .5, 1, 3), (27, 1.2, 1, 2), (19, 7.5, 1, 3)):
            self.assertEqual(shot(x, y, hoop)[0]["points"], points, (x, y))
        self.assertEqual(shot(3, 7, **{"1.0": "made"})[0]["mark"], "made")
        self.assertEqual(shot(3, 7, **{"1.0": "none"}), [])
        f = {"start": 1.0, "end": 1.5, "hoop": 0, "from": [[8.5, 7.5]], "to": [], "path": []}
        self.assertEqual(flight.shots([f], [], {}, pl.HOOPS, {}, half=True)[0]["points"], 2)

    def test_free_throw_needs_a_still_shooter_on_the_line_with_nobody_near(self):
        stay = lambda id, team, x, y, move=0: {"id": id, "team": team, "points": [[n / 10, x + move * n / 10, y] for n in range(41)]}
        rival, hoop = stay(2, 1, 3, 10), pl.HOOPS[0]
        free = lambda me, other=rival: flight.free_throw(me, 4.0, hoop, [me, other])
        self.assertTrue(free(stay(1, 0, 5.8, 7.5)))
        self.assertFalse(free(stay(1, 0, 8.5, 7.5)))
        self.assertFalse(free(stay(1, 0, 4.0, 7.5, .6)))
        self.assertFalse(free(stay(1, 0, 5.8, 7.5), stay(2, 1, 4.8, 7.5)))

    def test_fixing_the_type_makes_or_unmakes_a_free_throw(self):
        shot = lambda free, far: {"t": 5.0, "id": 1, "free": free, "far": far, "close": False, "points": 1}
        attack, said = [{"t": 2.0, "end": 6.0, "team": 0}], lambda name: [{"t": 4.0, "type": name}]
        for free, far, name, half, want in ((False, True, "フリースロー", True, (True, False, 1)), (True, False, "1対1", False, (False, False, 2)), (False, True, "1対1", True, None)):
            shots = [shot(free, far)]
            self.assertEqual(flight.retype(shots, attack, said(name), {1: 0}, half), want is not None)
            self.assertEqual(tuple(shots[0][k] for k in ("free", "far", "points")), want or (free, far, 1))
        self.assertFalse(flight.retype([shot(False, False)], attack, said("フリースロー"), {1: 1}, True))  # 相手のシュート

    def test_shot_is_not_a_pass_to_rebounder(self):
        tracks = [{"id": i, "team": 0, "points": [[t / 10, 2.0 * i, 5.0] for t in range(60)]} for i in (1, 3)]
        path = [[t / 10, 0, 0, .5, [[2.0 if t < 20 else 6.0, 5.0]]] for t in range(50) if not 20 <= t <= 30]
        f = {"start": 2.0, "end": 3.0, "hoop": 0, "from": [[2.0, 5.0]], "to": [[6.0, 5.0]]}
        self.assertEqual(ball.possession(path, tracks, [f])["moves"], [])
        self.assertEqual([m["kind"] for m in ball.possession(path, tracks, [{**f, "hoop": None}])["moves"]], ["pass"])

    def test_shooter_is_steady_holder_when_lost_in_the_air(self):
        t = lambda id, a, b, x: {"id": id, "team": 0, "points": [[i / 10, x, 7.0] for i in range(a, b)]}
        tracks = [t(5, 0, 28, 3.0), t(12, 20, 40, 0.5)]  # 5 は跳んだ時に見失い、奥に座る 12 だけが残る
        path = [[i / 10, 0, 0, .5, [[3.0, 7.0]]] for i in range(27)]
        f = {"start": 3.1, "end": 3.6, "hoop": 0, "from": [[0.5, 7.0]], "to": [], "path": []}
        shooters = ball.possession(path, tracks, [f])["shooters"]
        self.assertEqual(shooters, {3.1: 5})
        self.assertEqual(flight.shots([f], tracks, {}, pl.HOOPS, shooters)[0]["x"], 3.0)

    def test_blobs_follow_moving_ball_on_video(self):
        blobs, r = flight.Blobs(SIZE, 20), np.random.default_rng(0)
        for t, x, y in arc(100, 250, 6, 5):
            img = np.full((400, 600, 3), 120, np.uint8)
            cv2.circle(img, (round(x), round(y)), 6, (20, 60, 200), -1)
            blobs.add(t, np.uint8(np.clip(img + r.normal(0, 2, img.shape), 0, 255)))
        found = blobs.finish()
        truth = {round(t, 3): (x, y) for t, x, y in arc(100, 250, 6, 5)}
        self.assertGreaterEqual(len(found), 14)
        for t, x, y in found:
            self.assertLess(math.dist((x, y), truth[round(t, 3)]), 2)

    def test_hoop_from_floor_only(self):
        f, eye = 950, np.array([16.7, 17.2, 4.0])
        z = np.array([5, 7, .5]) - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1])
        x /= np.linalg.norm(x)
        R = np.array([x, np.cross(z, x), z])
        P = np.diag([f, f, 1]) @ np.column_stack([R, -R @ eye])
        P += np.outer([640, 360, 0], P[2])
        q = P @ [1.575, 7.5, 3.05, 1]
        got = pl.hoops(np.linalg.inv(P[:, [0, 1, 3]]), (1280, 720))
        self.assertEqual(got[0][3], 0)
        self.assertLess(math.dist(got[0][:2], q[:2] / q[2]), .5)

    def test_half_court_behind_baseline_camera(self):
        # 屋外3x3の実際の位置合わせ。カメラは11mの線の手前にあり、14m地点は画面に映らない
        H, _ = pl.fit_homography([(2699, 1172), (876, 1238), (3750, 1727), (108, 1970)], [(0, 0), (0, 15), (11, 0), (11, 15)])
        found = pl.hoops(H, (3840, 2160), half=True)
        self.assertEqual([r[3] for r in found], [0])
        self.assertLess(math.dist(found[0][:2], (1822, 857)), 40)  # 映像から目で読んだリングの中心
        self.assertTrue(pl.on_court((11.4, 7), half=True))
        self.assertFalse(pl.on_court((12, 7), half=True))
        self.assertTrue(pl.on_court((12, 7)))
        self.assertTrue(all(x <= pl.HALF for _, x, _ in pl.HALF_LANDMARKS))


if __name__ == "__main__":
    unittest.main()
