import unittest

import numpy as np

import pipeline as pl


def track(color, start=0, end=10):
    return {"t": [start, end], "c": [color, color]}


class TeamTest(unittest.TestCase):
    def test_bystanders_are_not_a_team(self):
        yellow, green, black = (200, 122, 178), (180, 94, 157), (60, 134, 118)
        teams = pl.split_teams([track(c) for c in [yellow] * 3 + [green] * 3 + [black] * 2])
        self.assertEqual([len(set(teams[i:i + 3])) for i in (0, 3, 6)], [1, 1, 1])
        self.assertEqual({teams[0], teams[3]}, {0, 1})
        self.assertEqual(teams[6], -1)

    def test_broken_tracks_count_once_per_moment(self):
        red, blue = (150, 170, 150), (150, 130, 90)
        teams = pl.split_teams([track(red), track(red), track(blue, 0, 5), track(blue, 5.5, 10), track(blue)])
        self.assertEqual(teams[0], teams[1])
        self.assertEqual({teams[0], teams[2]}, {0, 1})
        self.assertEqual(len(set(teams[2:])), 1)

    def test_few_tracks(self):
        self.assertEqual(pl.split_teams([]), [])
        self.assertEqual(pl.split_teams([track((150, 170, 150))]), [0])


RED, BLUE = np.array([150.0, 170, 150]), np.array([150.0, 130, 90])


def walk(start, end, x0, speed, color, y=5.0, look=None):
    t = np.arange(round(start * 10), round(end * 10)) / 10
    return {"t": list(t), "p": [np.array([x0 + speed * (s - start), y]) for s in t], "c": [color] * len(t), "f": [look] * len(t)}


class StitchTest(unittest.TestCase):
    def spans(self, tracks):
        return [(round(float(k["t"][0]), 1), round(float(k["t"][-1]), 1)) for k in pl.stitch(tracks)]

    def test_lost_player_continues(self):
        self.assertEqual(self.spans([walk(0, 3, 2, 1, RED), walk(4, 7, 6, 1, RED)]), [(0.0, 6.9)])

    def test_crossing_opponents_keep_their_colors(self):
        # すれ違った直後に番号が入れ替わった2本。見失った所で切り、色の合う方へつなぎ直す
        def both(a, b):
            return {key: a[key] + b[key] for key in "tpcf"}
        swapped = [both(walk(0, 3, 2, 1, RED), walk(3.3, 6, 4.7, -1, BLUE)), both(walk(0, 3, 8, -1, BLUE), walk(3.3, 6, 5.3, 1, RED))]
        found = pl.stitch(swapped)
        self.assertEqual(len(found), 2)
        for k in found:
            self.assertEqual(len({tuple(c) for c in k["c"]}), 1)

    def test_people_seen_together_are_never_joined(self):
        self.assertEqual(len(pl.stitch([walk(0, 5, 2, 0, RED), walk(2, 7, 2.5, 0, RED)])), 2)

    def test_teammates_told_apart_by_look(self):
        a, b = np.zeros(8), np.zeros(8)
        a[0] = b[1] = 1
        tracks = [walk(0, 3, 2, 0, RED, 5, a), walk(0, 3, 2, 0, RED, 6, b), walk(4, 7, 2, 0, RED, 5.5, a), walk(4, 7, 2, 0, RED, 5.4, b)]
        looks = {(round(float(k["p"][0][1]), 1), round(float(k["p"][-1][1]), 1)) for k in pl.stitch(tracks)}
        self.assertEqual(looks, {(5.0, 5.5), (6.0, 5.4)})

    def test_too_far_or_too_long_gone(self):
        self.assertEqual(len(pl.stitch([walk(0, 3, 2, 0, RED), walk(3.5, 6, 12, 0, RED)])), 2)
        self.assertEqual(len(pl.stitch([walk(0, 3, 2, 0, RED), walk(9, 12, 2, 0, RED)])), 2)

    def test_build_tracks_without_people(self):
        self.assertEqual(pl.build_tracks([(0.0, [], [], []), (0.1, [], [], [])], np.eye(3)), [])


if __name__ == "__main__":
    unittest.main()
