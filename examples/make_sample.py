"""确定性生成轻量级城市街景合成点云示例（520 点，覆盖 0–5 全 6 类标签并含负坐标）。"""

import argparse
from pathlib import Path

import numpy as np

DEFAULT_SEED = 2026
DEFAULT_OUTPUT = Path(__file__).with_name("scene_1.txt")


def generate_sample_points(seed: int = DEFAULT_SEED) -> np.ndarray:
    """生成 (520, 5) 数组，列定义为 x y z intensity label。"""
    rng = np.random.default_rng(seed)
    blocks = []

    # 0 - Other (路侧护栏/街具，40 点，含负坐标)
    ox = rng.uniform(-18.5, -10.5, 40)
    oy = rng.normal(-5.2, 0.2, 40)
    oz = rng.uniform(-0.25, 1.1, 40)
    blocks.append(np.column_stack([ox, oy, oz, rng.uniform(0.35, 0.55, 40), np.full(40, 0)]))

    # 1 - Buildings (西北侧建筑立面与屋顶，140 点)
    bx = rng.uniform(-16.0, -3.5, 140)
    by = rng.uniform(5.5, 14.5, 140)
    bz = rng.uniform(0.0, 13.5, 140)
    blocks.append(np.column_stack([bx, by, bz, rng.uniform(0.70, 0.92, 140), np.full(140, 1)]))

    # 2 - Trees (东北与南侧行道树冠，110 点)
    tx1 = rng.uniform(4.0, 15.0, 75)
    ty1 = rng.uniform(5.5, 13.5, 75)
    tz1 = rng.uniform(0.5, 8.2, 75)
    tx2 = rng.uniform(2.0, 14.0, 35)
    ty2 = rng.uniform(-10.5, -6.5, 35)
    tz2 = rng.uniform(0.2, 6.8, 35)
    tx = np.concatenate([tx1, tx2])
    ty = np.concatenate([ty1, ty2])
    tz = np.concatenate([tz1, tz2])
    blocks.append(np.column_stack([tx, ty, tz, rng.uniform(0.45, 0.70, 110), np.full(110, 2)]))

    # 3 - Cars (主干道两辆汽车点簇，60 点)
    cx1 = rng.uniform(-7.0, -2.6, 30)
    cy1 = rng.uniform(-2.0, 0.0, 30)
    cx2 = rng.uniform(5.0, 9.4, 30)
    cy2 = rng.uniform(0.4, 2.3, 30)
    cx = np.concatenate([cx1, cx2])
    cy = np.concatenate([cy1, cy2])
    cz = rng.uniform(0.05, 1.65, 60)
    blocks.append(np.column_stack([cx, cy, cz, rng.uniform(0.80, 0.98, 60), np.full(60, 3)]))

    # 4 - Roads (东西向道路路面，130 点，z 含轻微负高程)
    rx = rng.uniform(-20.0, 20.0, 130)
    ry = rng.uniform(-3.8, 3.8, 130)
    rz = rng.normal(-0.15, 0.04, 130)
    blocks.append(np.column_stack([rx, ry, rz, rng.uniform(0.25, 0.45, 130), np.full(130, 4)]))

    # 5 - Poles (道路南侧两根路灯杆，40 点)
    px = np.concatenate([rng.normal(-11.0, 0.12, 20), rng.normal(8.5, 0.12, 20)])
    py = rng.normal(-4.4, 0.12, 40)
    pz = rng.uniform(-0.15, 6.2, 40)
    blocks.append(np.column_stack([px, py, pz, rng.uniform(0.65, 0.85, 40), np.full(40, 5)]))

    return np.vstack(blocks)


def write_sample_file(output_path: Path = DEFAULT_OUTPUT, seed: int = DEFAULT_SEED) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    points = generate_sample_points(seed=seed)
    header = "# P2Txt synthetic urban street scene (520 points: x y z intensity label)\n"
    with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(header)
        for row in points:
            handle.write(
                f"{row[0]:.4f} {row[1]:.4f} {row[2]:.4f} {row[3]:.3f} {int(row[4])}\n"
            )
    return output_path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="生成 P2Txt 轻量级合成点云示例文件（examples/scene_1.txt）"
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="输出点云 .txt 路径（默认 examples/scene_1.txt）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="随机种子（默认 2026）",
    )
    args = parser.parse_args(argv)
    out = write_sample_file(Path(args.output), seed=args.seed)
    print(f"Generated sample point cloud: {out}")


if __name__ == "__main__":
    main()
