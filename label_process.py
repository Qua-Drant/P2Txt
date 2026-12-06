import argparse
import warnings

import numpy as np


def merge_labels(points):
    """把后面各列中不为 NaN 的标签依次前移，返回前 5 列。"""
    points = np.array(points, dtype=float, copy=True)
    if points.ndim == 1:
        if points.size == 0:
            raise ValueError("点云数据为空，至少需要 5 列。")
        points = points.reshape(1, -1)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 5:
        raise ValueError(
            f"点云数据至少需要 5 列且不能为空，实际形状为 {points.shape}。"
        )

    for i in range(1, points.shape[1] - 4):
        valid_indices = ~np.isnan(points[:, -i])
        points[valid_indices, -(i + 1)] = points[valid_indices, -i]
    return points[:, :5]


def process_file(before_file, after_file):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore',
            message='loadtxt: input contained no data',
            category=UserWarning,
        )
        points = np.loadtxt(before_file, ndmin=2, encoding='utf-8-sig')
    if points.size == 0 or points.ndim != 2 or points.shape[1] < 5:
        raise ValueError(
            f"输入点云至少需要 5 列有效数据，实际形状为 {points.shape}：{before_file}"
        )
    np.savetxt(after_file, merge_labels(points), fmt='%.8f', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description='合并点云标签列，输出 5 列 .txt')
    parser.add_argument('before_file', help='输入 .txt（5 列或更多）')
    parser.add_argument('after_file', help='输出 .txt（5 列）')
    args = parser.parse_args(argv)
    process_file(args.before_file, args.after_file)


if __name__ == '__main__':
    main()
