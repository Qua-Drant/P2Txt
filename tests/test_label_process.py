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

    def test_seven_columns_multi_round_shift(self):
        points = np.array([
            [1.0, 2.0, 3.0, 9.0, 0.0, np.nan, 5.0],
            [1.0, 2.0, 3.0, 9.0, 0.0, 4.0, np.nan],
            [1.0, 2.0, 3.0, 9.0, 0.0, 4.0, 6.0],
            [1.0, 2.0, 3.0, 9.0, 7.0, np.nan, np.nan],
        ])
        result = label_process.merge_labels(points)
        self.assertEqual(result.shape, (4, 5))
        np.testing.assert_array_equal(result[:, 4], [5.0, 4.0, 6.0, 7.0])

    def test_eight_columns_multi_round_shift(self):
        points = np.array([
            [1.0, 2.0, 3.0, 9.0, 0.0, np.nan, np.nan, 8.0],
            [1.0, 2.0, 3.0, 9.0, 0.0, 3.0, np.nan, np.nan],
            [1.0, 2.0, 3.0, 9.0, 0.0, 3.0, 5.0, np.nan],
            [1.0, 2.0, 3.0, 9.0, 0.0, 3.0, 5.0, 9.0],
            [1.0, 2.0, 3.0, 9.0, 2.0, np.nan, np.nan, np.nan],
        ])
        result = label_process.merge_labels(points)
        self.assertEqual(result.shape, (5, 5))
        np.testing.assert_array_equal(result[:, 4], [8.0, 3.0, 5.0, 9.0, 2.0])

    def test_fewer_than_five_columns_raises_value_error(self):
        with self.assertRaises(ValueError):
            label_process.merge_labels(np.ones((2, 4)))
        with self.assertRaises(ValueError):
            label_process.merge_labels(np.array([1.0, 2.0, 3.0, 4.0]))


class MainTest(unittest.TestCase):
    def test_main_reads_and_writes_given_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = os.path.join(tmp, 'before.txt')
            after = os.path.join(tmp, 'after.txt')
            np.savetxt(
                before,
                [[1.0, 2.0, 3.0, 10.0, 0.0, 4.0], [5.0, 6.0, 7.0, 20.0, 1.0, np.nan]],
            )
            label_process.main([before, after])
            np.testing.assert_array_equal(
                np.loadtxt(after),
                [[1.0, 2.0, 3.0, 10.0, 4.0], [5.0, 6.0, 7.0, 20.0, 1.0]],
            )

    def test_single_row_file_supported_via_ndmin2(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = os.path.join(tmp, 'single.txt')
            after = os.path.join(tmp, 'single_out.txt')
            np.savetxt(before, [[1.0, 2.0, 3.0, 10.0, 0.0, 4.0]])
            label_process.main([before, after])
            np.testing.assert_array_equal(
                np.loadtxt(after, ndmin=2),
                [[1.0, 2.0, 3.0, 10.0, 4.0]],
            )

    def test_utf8_bom_input_file_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = os.path.join(tmp, 'bom_in.txt')
            after = os.path.join(tmp, 'bom_out.txt')
            with open(before, 'w', encoding='utf-8-sig') as f:
                f.write('1.0 2.0 3.0 10.0 0.0 5.0\n')
            label_process.process_file(before, after)
            np.testing.assert_array_equal(
                np.loadtxt(after, ndmin=2),
                [[1.0, 2.0, 3.0, 10.0, 5.0]],
            )

    def test_file_with_fewer_than_five_columns_or_empty_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            four_col = os.path.join(tmp, 'four.txt')
            empty_file = os.path.join(tmp, 'empty.txt')
            after = os.path.join(tmp, 'after.txt')
            np.savetxt(four_col, [[1.0, 2.0, 3.0, 4.0]])
            with open(empty_file, 'w', encoding='utf-8'):
                pass

            with self.assertRaises(ValueError):
                label_process.process_file(four_col, after)
            with self.assertRaises(ValueError):
                label_process.process_file(empty_file, after)


if __name__ == '__main__':
    unittest.main()
