import os
import tempfile
import unittest

import numpy as np

import label_process


class MergeLabelsTest(unittest.TestCase):
    def test_last_column_overrides_label_where_not_nan(self):
        points = np.array([
            [1.0, 2.0, 3.0, 10.0, 0.0, 4.0],
            [5.0, 6.0, 7.0, 20.0, 1.0, np.nan],
        ])
        result = label_process.merge_labels(points)
        np.testing.assert_array_equal(result, [
            [1.0, 2.0, 3.0, 10.0, 4.0],
            [5.0, 6.0, 7.0, 20.0, 1.0],
        ])

    def test_does_not_modify_input(self):
        points = np.array([[1.0, 2.0, 3.0, 10.0, 0.0, 4.0]])
        label_process.merge_labels(points)
        self.assertEqual(points[0, 4], 0.0)

    def test_five_columns_pass_through(self):
        points = np.array([[1.0, 2.0, 3.0, 10.0, 2.0]])
        np.testing.assert_array_equal(label_process.merge_labels(points), points)


class MainTest(unittest.TestCase):
    def test_main_reads_and_writes_given_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = os.path.join(tmp, 'before.txt')
            after = os.path.join(tmp, 'after.txt')
            np.savetxt(before, [[1.0, 2.0, 3.0, 10.0, 0.0, 4.0], [5.0, 6.0, 7.0, 20.0, 1.0, np.nan]])
            label_process.main([before, after])
            np.testing.assert_array_equal(np.loadtxt(after), [[1.0, 2.0, 3.0, 10.0, 4.0], [5.0, 6.0, 7.0, 20.0, 1.0]])


if __name__ == '__main__':
    unittest.main()
