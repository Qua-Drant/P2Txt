import argparse

import numpy as np


def merge_labels(points):
    """把后面各列中不为 NaN 的标签依次前移，返回前 5 列。"""
    points = points.copy()
    for i in range(1, points.shape[1] - 4):
        # 找到最后一列不为NaN的值的索引
        valid_indices = ~np.isnan(points[:, -i])
        # 将最后一列不为NaN的值赋值给倒数第二列对应位置的值
        points[valid_indices, -(i + 1)] = points[valid_indices, -i]
    return points[:, :5]


def process_file(before_file, after_file):
    points = np.loadtxt(before_file)
    np.savetxt(after_file, merge_labels(points), fmt='%.8f')


def main(argv=None):
    parser = argparse.ArgumentParser(description='合并点云标签列，输出 5 列 .txt')
    # 用软件修改后保存的.txt文件,有6列值
    parser.add_argument('before_file', help='输入 .txt（6 列或更多）')
    # 用代码修改后保存的.txt路径，有5列值
    parser.add_argument('after_file', help='输出 .txt（5 列）')
    args = parser.parse_args(argv)
    process_file(args.before_file, args.after_file)


if __name__ == '__main__':
    main()
