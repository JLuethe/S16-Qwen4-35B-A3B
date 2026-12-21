"""CPU fixtures only. No device operations."""
import unittest
from queue_trace import durations


class Events(unittest.TestCase):
    def test_alternating(self):
        def host(i):
            return [i, *[i*10+x for x in [0,1,2,6,9,10]]]
        def worker(i):
            return [i*10+x for x in [1.5,3,4,7,8]]
        h = {i:host(i) for i in range(10)}
        w = {i:worker(i) for i in reversed(range(10))}
        rows = list(durations(h,w))
        self.assertEqual([r[0] for r in rows],list(range(10)))
        self.assertTrue(all(r[-3:] == (3,1,10) for r in rows))
        for bad in [dict(w,extra=[]), {}, {**w,3:[31,32,33,34,40]}]:
            with self.assertRaises(ValueError):
                list(durations(h,bad))
        with self.assertRaises(ValueError):
            list(durations({**h,2:host(0)},{**w,2:worker(0)}))


if __name__ == '__main__':
    unittest.main()
