import argparse
import os
import re
import warnings

SCENE_OUTPUT_RE = re.compile(r'^scene_\d+\.txt$', re.IGNORECASE)
OUT_SEGMENT_RE = re.compile(r'(?i)(^|[_\-.])out([_\-.]|$)')
FILE_NUMBER_RE = re.compile(r'_(\d+)\.txt$', re.IGNORECASE)


def process_las_files(folder_path, output_dir=None):
    target_dir = folder_path if output_dir is None else output_dir

    # 第一阶段：排序扫描普通 .txt 文件并做整批撞号预检，冲突时不落盘
    jobs = []
    seen_numbers = {}

    for filename in sorted(os.listdir(folder_path)):
        file_path = os.path.join(folder_path, filename)
        if not os.path.isfile(file_path) or not filename.lower().endswith('.txt'):
            continue
        if SCENE_OUTPUT_RE.match(filename):
            continue
        if OUT_SEGMENT_RE.search(filename):
            continue

        match = FILE_NUMBER_RE.search(filename)
        if match is None:
            warnings.warn(
                f"跳过文件名未匹配 '_<编号>.txt' 的文件: {filename}",
                UserWarning,
                stacklevel=2,
            )
            continue

        raw_num = match.group(1)
        num_key = int(raw_num)
        new_filename = f'scene_{raw_num}.txt'

        if num_key in seen_numbers:
            prev_name = seen_numbers[num_key]
            raise ValueError(
                f"输出编号冲突：{prev_name!r} 与 {filename!r} 均映射到编号 {num_key}（{new_filename}）。"
            )
        seen_numbers[num_key] = filename
        jobs.append((file_path, os.path.join(target_dir, new_filename)))

    if output_dir is not None and jobs:
        os.makedirs(target_dir, exist_ok=True)

    # 第二阶段：预检通过后按 UTF-8（兼容 BOM）逐文件转换写出
    for src_path, dst_path in jobs:
        processed_lines = []
        with open(src_path, 'r', encoding='utf-8-sig') as src_file:
            for line in src_file:
                columns = line.split()
                if len(columns) >= 7:
                    new_line = ' '.join(
                        [columns[0], columns[1], columns[2], columns[6], '0']
                    ) + '\n'
                    processed_lines.append(new_line)

        with open(dst_path, 'w', encoding='utf-8') as dst_file:
            dst_file.writelines(processed_lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='把目录下的点云 .txt 转成 5 列的 scene_<编号>.txt'
    )
    parser.add_argument('folder_path', help='含原始 .txt 的输入目录')
    parser.add_argument(
        '-o',
        '--output-dir',
        default=None,
        help='可选输出目录（默认写回输入目录）',
    )
    args = parser.parse_args(argv)
    process_las_files(args.folder_path, output_dir=args.output_dir)


if __name__ == '__main__':
    main()
