import os
import tempfile
import unittest

import orgtxt2txt


def _write(path, text):
    with open(path, 'w') as f:
        f.write(text)


def _read(path):
    with open(path) as f:
        return f.read()


class ProcessLasFilesTest(unittest.TestCase):
    def test_keeps_columns_1_2_3_7_and_appends_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(os.path.join(tmp, 'Area_3.txt'), '1 2 3 4 5 6 7\n8 9 10 11 12 13 14 15\nshort line\n')
            orgtxt2txt.process_las_files(tmp)
            self.assertEqual(_read(os.path.join(tmp, 'scene_3.txt')), '1 2 3 7 0\n8 9 10 14 0\n')

    def test_skips_out_files_and_non_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(os.path.join(tmp, 'Area_out_1.txt'), '1 2 3 4 5 6 7\n')
            _write(os.path.join(tmp, 'Area_2.csv'), '1 2 3 4 5 6 7\n')
            orgtxt2txt.process_las_files(tmp)
            self.assertEqual(sorted(os.listdir(tmp)), ['Area_2.csv', 'Area_out_1.txt'])

    def test_main_uses_folder_argument(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(os.path.join(tmp, 'Area_5.txt'), '1 2 3 4 5 6 7\n')
            orgtxt2txt.main([tmp])
            self.assertTrue(os.path.exists(os.path.join(tmp, 'scene_5.txt')))


if __name__ == '__main__':
    unittest.main()
