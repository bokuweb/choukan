import unittest

import numpy as np

import pipeline as pl


def track(color, start=0, end=10):
    t = np.arange(start, end + .1, .5)
    return {"t": t, "c": [color] * len(t)}


class TeamTest(unittest.TestCase):
    def test_bystanders_are_not_a_team(self):
        yellow, green, black = (200, 122, 178), (180, 94, 157), (60, 134, 118)
        teams = pl.split_teams([track(c) for c in [yellow] * 3 + [green] * 3 + [black] * 2])
        self.assertEqual([len(set(teams[i:i + 3])) for i in (0, 3, 6)], [1, 1, 1])
        self.assertEqual({teams[0], teams[3]}, {0, 1})
        self.assertEqual(teams[6], -1)

    def test_time_out_of_sight_does_not_count(self):
        pink, purple, black = (180, 153, 126), (120, 146, 103), (42, 134, 121)
        # 桃の断片は最初と最後に映っただけ。ずっといた人と数えると、審判を紫に入れて4対4に見える
        rare = {"t": np.array([0, .5, 9.5, 10]), "c": [pink] * 4}
        teams = pl.split_teams([track(c) for c in [pink] * 3 + [purple] * 3 + [black]] + [rare])
        self.assertEqual({teams[0], teams[3]}, {0, 1})
        self.assertEqual(teams[6], -1)

    def test_broken_tracks_count_once_per_moment(self):
        red, blue = (150, 170, 150), (150, 130, 90)
        teams = pl.split_teams([track(red), track(red), track(blue, 0, 5), track(blue, 5.5, 10), track(blue)])
        self.assertEqual(teams[0], teams[1])
        self.assertEqual({teams[0], teams[2]}, {0, 1})
        self.assertEqual(len(set(teams[2:])), 1)

    def test_few_tracks(self):
        # 審判が2人いて、紫のチームに色が近い
        purple, pink, dark = (100, 147, 100), (180, 154, 125), (40, 134, 121)
        teams = pl.split_teams([track(purple)] * 3 + [track(pink)] * 3 + [track(dark), track(dark, 3, 10)])
        self.assertEqual(teams[6:], [-1, -1])
        self.assertEqual(pl.split_teams([]), [])
        self.assertEqual(pl.split_teams([track((150, 170, 150))]), [0])


RED, BLUE = np.array([150.0, 170, 150]), np.array([150.0, 130, 90])


def worn(number):
    """はっきり読めた背番号"""
    return None if number is None else np.eye(101)[number]


def walk(start, end, x0, speed, color, y=5.0, look=None, number=None):
    t = np.arange(round(start * 10), round(end * 10)) / 10
    return {"t": list(t), "p": [np.array([x0 + speed * (s - start), y]) for s in t], "c": [color] * len(t), "f": [look] * len(t), "n": [worn(number)] * len(t)}


class StitchTest(unittest.TestCase):
    def spans(self, tracks):
        return [(round(float(k["t"][0]), 1), round(float(k["t"][-1]), 1)) for k in pl.stitch(tracks)]

    def test_lost_player_continues(self):
        self.assertEqual(self.spans([walk(0, 3, 2, 1, RED), walk(4, 7, 6, 1, RED)]), [(0.0, 6.9)])

    def test_crossing_opponents_keep_their_colors(self):
        # すれ違った直後に番号が入れ替わった2本。見失った所で切り、色の合う方へつなぎ直す
        def both(a, b):
            return {key: a[key] + b[key] for key in "tpcfn"}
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

    def test_swapped_teammates_are_untangled_by_numbers(self):
        # 見失わずに番号だけが入れ替わった味方2人。最も近づいた時点(3秒)で切り、番号の合う方へつなぐ
        def both(a, b):
            return {key: a[key] + b[key] for key in "tpcfn"}
        found = pl.stitch([both(walk(0, 3, 2, 1, RED, 5, None, 4), walk(3, 6, 5, -1, RED, 5, None, 10)),
                           both(walk(0, 3, 8, -1, RED, 5.2, None, 10), walk(3, 6, 5, 1, RED, 5.2, None, 4))])
        ends = {k["number"]: (round(float(k["p"][0][0]), 1), round(float(k["p"][-1][0]), 1)) for k in found}
        self.assertEqual(ends, {4: (2.0, 7.9), 10: (8.0, 2.1)})

    def test_number_joins_after_a_long_absence(self):
        self.assertEqual(self.spans([walk(0, 3, 2, 0, RED, number=7), walk(20, 23, 9, 0, RED, number=7)]), [(0.0, 22.9)])
        self.assertEqual(len(pl.stitch([walk(0, 3, 2, 0, RED, number=7), walk(3.5, 6, 2, 0, RED, number=1)])), 2)
        self.assertEqual(len(pl.stitch([walk(0, 3, 2, 0, RED, number=7), walk(3.5, 6, 2, 0, BLUE, number=7)])), 2)

    def test_same_number_on_both_teams(self):
        # 赤と青の7番は、同時に映っていなくても別人
        found = pl.stitch([walk(0, 5, 2, 0, RED, number=7), walk(0, 12, 4, 0, RED, 7, number=3), walk(6, 12, 2, 0, BLUE, number=7), walk(0, 12, 9, 0, BLUE, 9, number=3)])
        self.assertEqual(sorted((k["number"], len(k["t"])) for k in found), [(3, 120), (3, 120), (7, 50), (7, 60)])

    def test_fragment_goes_to_the_only_absent_teammate(self):
        tracks = [walk(0, 8, 2, 0, RED, number=4), walk(12, 20, 2, 0, RED, number=4), walk(0, 20, 5, 0, RED, 9, number=5), walk(0, 20, 9, 0, BLUE, 7, number=6), walk(0, 20, 12, 0, BLUE, 2, number=8)]
        found = pl.stitch([*tracks, walk(8.5, 11.5, 2.5, 0, RED)])
        self.assertEqual(sorted((k["number"], len(k["t"])) for k in found), [(4, 190), (5, 200), (6, 200), (8, 200)])
        # 全員が映っている間に現れた人は、誰にも足さない
        self.assertEqual(len(pl.stitch([*tracks, walk(2, 6, 7, 0, RED, 1)])), 5)

        # 名簿にない番号は読み違いとみなし、同じチームの別の人の番号なら足さない
        size = lambda n: sorted(len(k["t"]) for k in pl.stitch([*tracks, walk(8.5, 11.5, 2.5, 0, RED, number=n)]))
        self.assertEqual(size(14), [190, 200, 200, 200])
        self.assertEqual(size(5), [30, 160, 200, 200, 200])

    def test_names_only_for_players_seen_long_enough(self):
        H = np.eye(3)
        def frames(people, end=40):
            for t in np.arange(end * 10) / 10:
                now = [(x, c, n) for a, b, x, c, n in people if a <= t < b]
                yield t, [(x - .2, 3.0, x + .2, 5.0) for x, *_ in now], [c for _, c, _ in now], [None] * len(now), [worn(n) for *_, n in now]
        dark = np.array([60.0, 134, 118])
        found = pl.build_tracks(list(frames([(0, 40, 2, RED, 4), (0, 40, 5, RED, 5), (0, 40, 8, BLUE, 6), (0, 40, 11, BLUE, 8), (0, 40, 14, dark, 3), (20, 25, 17, BLUE, 9)])), H)
        self.assertEqual(sorted(k["name"] for k in found), ["", "", "#4", "#5", "#6", "#8"])

    def test_nine_seen_as_ninety_nine(self):
        k = walk(0, 6, 2, 0, RED, number=9)
        k["n"][40:55] = [worn(99)] * 15
        self.assertEqual([(g["number"], len(g["t"])) for g in pl.stitch([k])], [(9, 60)])

    def test_a_few_misreadings_do_not_cut(self):
        k = walk(0, 6, 2, 0, RED, number=10)
        k["n"][20] = k["n"][21] = worn(1)
        self.assertEqual([(g["number"], len(g["t"])) for g in pl.stitch([k])], [(10, 60)])

    def test_build_tracks_without_people(self):
        self.assertEqual(pl.build_tracks([(0.0, [], [], []), (0.1, [], [], [])], np.eye(3)), [])


if __name__ == "__main__":
    unittest.main()
