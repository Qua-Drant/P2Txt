import os
import tempfile
import unittest

import orgtxt2txt


def _write(path, text):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def _read(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()


class ProcessLasFilesTest(unittest.TestCase):
    def test_keeps_columns_1_2_3_7_and_appends_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(
                os.path.join(tmp, 'Area_3.txt'),
                '1 2 3 4 5 6 7\n8 9 10 11 12 13 14 15\nshort line\n',
            )
            orgtxt2txt.process_las_files(tmp)
            self.assertEqual(
                _read(os.path.join(tmp, 'scene_3.txt')),
                '1 2 3 7 0\n8 9 10 14 0\n',
            )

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

    def test_second_run_does_not_wipe_existing_scene_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            area_path = os.path.join(tmp, 'Area_3.txt')
            scene_path = os.path.join(tmp, 'scene_3.txt')
            _write(area_path, '1 2 3 4 5 6 7\n')

            orgtxt2txt.process_las_files(tmp)
            self.assertEqual(_read(scene_path), '1 2 3 7 0\n')

            # 第二次在同一目录运行不应把 scene_3.txt 清空
            orgtxt2txt.process_las_files(tmp)
            self.assertEqual(_read(scene_path), '1 2 3 7 0\n')

            # 即使删除原始输入只剩 scene_3.txt，再次运行也必须跳过而不清空
            os.remove(area_path)
            orgtxt2txt.process_las_files(tmp)
            self.assertEqual(_read(scene_path), '1 2 3 7 0\n')

    def test_out_filter_matches_word_segments_only_and_keeps_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(os.path.join(tmp, 'Route_1.txt'), '1 2 3 4 5 6 7\n')
            _write(os.path.join(tmp, 'layout_2.txt'), '2 3 4 5 6 7 8\n')
            _write(os.path.join(tmp, 'Area_out_3.txt'), '3 3 3 3 3 3 3\n')
            _write(os.path.join(tmp, 'out_4.txt'), '4 4 4 4 4 4 4\n')
            _write(os.path.join(tmp, 'Area-OUT_5.txt'), '5 5 5 5 5 5 5\n')
            _write(os.path.join(tmp, 'Area_6.out.txt'), '6 6 6 6 6 6 6\n')

            orgtxt2txt.process_las_files(tmp)
            self.assertEqual(_read(os.path.join(tmp, 'scene_1.txt')), '1 2 3 7 0\n')
            self.assertEqual(_read(os.path.join(tmp, 'scene_2.txt')), '2 3 4 8 0\n')
            for skipped_num in (3, 4, 5, 6):
                self.assertFalse(os.path.exists(os.path.join(tmp, f'scene_{skipped_num}.txt')))

    def test_unmatched_filename_warns_and_skips_while_multi_underscore_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(os.path.join(tmp, 'data.txt'), '1 2 3 4 5 6 7\n')
            _write(os.path.join(tmp, 'Area_abc.txt'), '1 2 3 4 5 6 7\n')
            _write(os.path.join(tmp, 'whu_campus_9.txt'), '9 8 7 6 5 4 3\n')
            os.mkdir(os.path.join(tmp, 'subdir_10.txt'))

            with self.assertWarns(UserWarning):
                orgtxt2txt.process_las_files(tmp)

            self.assertEqual(_read(os.path.join(tmp, 'scene_9.txt')), '9 8 7 3 0\n')
            self.assertFalse(os.path.exists(os.path.join(tmp, 'scene_10.txt')))

    def test_collision_precheck_aborts_before_writing_any_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = os.path.join(tmp, 'inputs')
            out_dir = os.path.join(tmp, 'outputs')
            os.mkdir(in_dir)
            # Area_1 字典序排在前面；若未做写前整批预检，scene_1.txt 会先落盘
            _write(os.path.join(in_dir, 'Area_1.txt'), '1 2 3 4 5 6 7\n')
            _write(os.path.join(in_dir, 'Area_3.txt'), '1 2 3 4 5 6 7\n')
            _write(os.path.join(in_dir, 'Bldg_3.txt'), '8 8 8 8 8 8 8\n')

            with self.assertRaises(ValueError):
                orgtxt2txt.process_las_files(in_dir, output_dir=out_dir)

            self.assertFalse(os.path.exists(out_dir))
            self.assertEqual(
                sorted(os.listdir(in_dir)),
                ['Area_1.txt', 'Area_3.txt', 'Bldg_3.txt'],
            )

            # 原地写出模式下同样不得落盘任何文件
            with self.assertRaises(ValueError):
                orgtxt2txt.process_las_files(in_dir)
            self.assertEqual(
                sorted(os.listdir(in_dir)),
                ['Area_1.txt', 'Area_3.txt', 'Bldg_3.txt'],
            )

    def test_utf8_and_output_dir_cli_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = os.path.join(tmp, 'raw')
            out_dir = os.path.join(tmp, 'converted')
            os.mkdir(in_dir)
            _write(
                os.path.join(in_dir, '武汉大学_12.txt'),
                '# 中文注释行列数不足自动忽略\n10 20 30 0 0 0 2\n',
            )

            orgtxt2txt.main([in_dir, '-o', out_dir])
            self.assertEqual(os.listdir(in_dir), ['武汉大学_12.txt'])
            self.assertEqual(_read(os.path.join(out_dir, 'scene_12.txt')), '10 20 30 2 0\n')

    def test_utf8_bom_input_does_not_leak_bom_into_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            bom_file = os.path.join(tmp, 'Area_15.txt')
            with open(bom_file, 'w', encoding='utf-8-sig') as f:
                f.write('1 2 3 4 5 6 7\n')
            orgtxt2txt.process_las_files(tmp)
            content = _read(os.path.join(tmp, 'scene_15.txt'))
            self.assertEqual(content, '1 2 3 7 0\n')
            self.assertFalse(content.startswith('\ufeff'))


if __name__ == '__main__':
    unittest.main()
