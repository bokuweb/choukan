import copy
import unittest

import edits


def track(id, t0, t1, y=0.0, **more):
    return {"id": id, "team": 0, "points": [[t / 10, t / 10, y] for t in range(t0, t1)], **more}


class EditsTest(unittest.TestCase):
    def test_merge_skips_gap_distance_and_keeps_name(self):
        src = [track(1, 0, 11), track(2, 30, 41, name="佐藤")]
        before = copy.deepcopy(src)
        out = edits.merge(src, 1, 2)
        self.assertEqual([k["id"] for k in out], [1])
        self.assertEqual((out[0]["distance"], out[0]["seconds"], out[0]["name"]), (2.0, 2.0, "佐藤"))
        self.assertEqual(src, before)

    def test_merge_is_order_independent_and_time_sorted(self):
        out = edits.merge([track(1, 30, 41), track(2, 0, 33)], 1, 2)
        t = [p[0] for p in out[0]["points"]]
        self.assertEqual((out[0]["id"], t), (1, sorted(set(t))))

    def test_merge_rejects_simultaneous_or_same(self):
        for pair in ([track(1, 0, 40), track(2, 10, 50)], [track(1, 0, 40), track(2, 10, 20)]):
            with self.assertRaises(ValueError):
                edits.merge(pair, 1, 2)
        with self.assertRaises(ValueError):
            edits.merge([track(1, 0, 40)], 1, 1)

    def test_split_then_merge_restores(self):
        src = [edits.measure(track(1, 0, 41, name="A")), track(5, 0, 5)]
        cut = edits.split(src, 1, 2.0)
        self.assertEqual(sorted(k["id"] for k in cut), [1, 5, 6])
        self.assertEqual(edits.merge(cut, 1, 6)[0], src[0])
        for t in (0, 9):
            with self.assertRaises(ValueError):
                edits.split(src, 1, t)

    def test_swap_twice_restores(self):
        src = [edits.measure(track(1, 0, 41, 1.0)), edits.measure(track(2, 0, 31, 5.0))]
        once = edits.swap(src, 1, 2, 2.0)
        self.assertEqual(once[0]["points"][-1], [3.0, 3.0, 5.0])
        self.assertEqual(edits.swap(once, 1, 2, 2.0), src)

    def test_update(self):
        out = edits.update([track(1, 0, 5)], 1, name="  田中 ", team=-1)
        self.assertEqual((out[0]["name"], out[0]["team"]), ("田中", -1))
        with self.assertRaises(ValueError):
            edits.update(out, 1, team=3)
        with self.assertRaises(ValueError):
            edits.update(out, 99, name="x")


if __name__ == "__main__":
    unittest.main()
