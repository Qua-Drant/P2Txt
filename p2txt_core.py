import math
import os
import re
import warnings

import matplotlib as mpl

mpl.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

MAX_2D_RENDER_POINTS = 500_000
DOWNSAMPLE_RANDOM_SEED = 42
VLM_MAX_IMAGE_SIDE = 1280
_MAX_SAFE_LABEL_INT = 1 << 53

CJK_FONT_FALLBACK = [
    "Microsoft YaHei",
    "SimHei",
    "PingFang SC",
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "Arial Unicode MS",
    "DejaVu Sans",
]


def configure_matplotlib_fonts() -> None:
    """配置跨平台中文字体回退链并修复负号显示。"""
    mpl.rcParams["font.sans-serif"] = list(CJK_FONT_FALLBACK)
    mpl.rcParams["axes.unicode_minus"] = False


configure_matplotlib_fonts()

LABEL_COLORS = {
    0: ("Other", "#A9A9A9"),
    1: ("Buildings", "#FF0000"),
    2: ("Trees", "#228B22"),
    3: ("Cars", "#0000FF"),
    4: ("Roads", "#FFFF00"),
    5: ("Poles", "#FFA500"),
}

I18N_TEXTS = {
    "en": {
        "window_title": "Point Cloud Scene Analyzer",
        "load_button": "Load Point Cloud (.txt)",
        "analyze_button": "Analyze Scene with VLM",
        "clear_button": "Clear Output && Views",
        "dark_mode_button": "Switch to Dark Mode",
        "light_mode_button": "Switch to Light Mode",
        "api_key_label": "Dashscope API Key:",
        "output_label": "VLM Analysis:",
        "views_tab_label": "Generated Views",
        "threed_view_tab_label": "3D View",
        "launch_3d_button": "Launch 3D Viewer",
        "threed_placeholder": "Load a point cloud and click 'Launch 3D Viewer'.",
        "status_ready": "Ready. Load a point cloud file.",
        "status_loading_file": "Loading file: {file_path}",
        "status_generating_views": "Generating 2D views...",
        "status_views_generated": "2D views generated. Ready for analysis or 3D view.",
        "status_views_skipped": "Point cloud loaded. 2D views skipped (no labels/data). Ready for 3D view or analysis if applicable.",
        "status_analyzing": "Analyzing scene with VLM... Please wait.",
        "status_analysis_complete": "Analysis complete.",
        "status_analysis_partial": "Receiving analysis...",
        "status_load_cancelled": "Loading cancelled.",
        "remember_key_checkbox": "Remember Key",
        "env_api_key_detected_placeholder": "Using DASHSCOPE_API_KEY from env",
        "env_api_key_hint": "Detected DASHSCOPE_API_KEY in environment; leave input blank to use it.",
        "cancel_button": "Cancel",
        "progress_title": "Processing",
        "error_title": "Error",
        "error_no_file": "Please load a point cloud file first.",
        "error_no_views": "Please generate views first (load a file).",
        "error_no_api_key": "Please enter your Dashscope API Key.",
        "error_loading_point_cloud": "Failed to load point cloud: {error}",
        "error_processing_file": "Error processing file: {error}",
        "error_generating_views": "Failed to generate 2D views: {error}",
        "error_loading_image": "Error loading image for display.",
        "error_launching_3d": "Failed to launch 3D viewer: {error}",
        "error_no_2d_views_for_vlm": "No 2D views available for VLM analysis. Please ensure point cloud has labels/data and views were generated.",
        "error_no_images_loaded": "No images loaded to analyze. Please check view generation.",
        "output_dir_name": "output_views",
        "top_view_name": "Top",
        "front_view_name": "Front",
        "side_view_name": "Side",
        "view_title_suffix": "View",
        "saved_view_message": "Saved",
        "render_complete_message": "2D view rendering complete, images saved in:",
        "language_select_label": "Language:",
        "views_placeholder": "Load a point cloud to generate 2D views (requires labels/data).",
        "system_prompt": (
            "You are a helpful AI assistant specializing in point cloud scene understanding. "
            "Given three orthogonal 2D projected views (top, front, side) of a 3D point cloud scene, "
            "describe the scene in detail. Identify major objects, their spatial relationships, "
            "and the overall environment type if possible. Be concise and informative."
        ),
        "user_prompt": "Please analyze these three views of a point cloud scene and provide a comprehensive description.",
    },
    "zh": {
        "window_title": "点云场景分析器",
        "load_button": "加载点云文件 (.txt)",
        "analyze_button": "调用VLM分析场景",
        "clear_button": "清除输出和视图",
        "dark_mode_button": "切换深色模式",
        "light_mode_button": "切换浅色模式",
        "api_key_label": "Dashscope API 密钥:",
        "output_label": "VLM分析结果:",
        "views_tab_label": "生成的视图",
        "threed_view_tab_label": "三维视图",
        "launch_3d_button": "启动三维查看器",
        "threed_placeholder": "加载点云后，点击“启动三维查看器”。",
        "status_ready": "就绪。请加载点云文件。",
        "status_loading_file": "正在加载文件: {file_path}",
        "status_generating_views": "正在生成二维视图...",
        "status_views_generated": "二维视图已生成。可以开始分析或查看三维视图。",
        "status_views_skipped": "点云已加载。二维视图已跳过（无标签/数据）。可进行三维查看或VLM分析（若适用）。",
        "status_analyzing": "正在调用VLM分析场景... 请稍候。",
        "status_analysis_complete": "分析完成。",
        "status_analysis_partial": "正在接收分析结果...",
        "status_load_cancelled": "已取消加载。",
        "remember_key_checkbox": "记住密钥",
        "env_api_key_detected_placeholder": "已检测到环境变量 DASHSCOPE_API_KEY",
        "env_api_key_hint": "已检测到环境变量 DASHSCOPE_API_KEY，输入框留空即可直接使用。",
        "cancel_button": "取消",
        "progress_title": "处理中",
        "error_title": "错误",
        "error_no_file": "请先加载点云文件。",
        "error_no_views": "请先生成视图 (加载文件)。",
        "error_no_api_key": "请输入您的Dashscope API密钥。",
        "error_loading_point_cloud": "加载点云失败: {error}",
        "error_processing_file": "处理文件出错: {error}",
        "error_generating_views": "生成二维视图失败: {error}",
        "error_loading_image": "错误：无法加载图片用于显示。",
        "error_launching_3d": "启动三维查看器失败: {error}",
        "error_no_2d_views_for_vlm": "无可用于VLM分析的二维视图，请确保点云包含有效数据与标签并已生成视图。",
        "error_no_images_loaded": "未加载可供分析的视图图片，请检查视图生成结果。",
        "output_dir_name": "output_views_zh",
        "top_view_name": "俯视图",
        "front_view_name": "正视图",
        "side_view_name": "侧视图",
        "view_title_suffix": "",
        "saved_view_message": "已保存",
        "render_complete_message": "二维视图渲染完成，图像保存在：",
        "language_select_label": "语言:",
        "views_placeholder": "加载点云以生成二维视图（需要标签/数据）。",
        "system_prompt": (
            "你是一个精通点云场景理解的AI助手。给定一个三维点云场景的三个正交二维投影视图"
            "（俯视图、正视图、侧视图），请详细描述这个场景。识别主要的物体，它们的空间关系，"
            "如果可能的话，判断整体环境类型。请做到简洁且信息丰富。"
        ),
        "user_prompt": "请分析这三张点云场景的视图，并提供一个全面的描述。",
    },
}


def hex_to_rgb_float(hex_color: str) -> tuple[float, float, float]:
    """将 #RRGGBB 颜色字符串转换为 0.0~1.0 的浮点 RGB 三元组。"""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError(f"无效的十六进制颜色: {hex_color!r}")
    return (
        int(cleaned[0:2], 16) / 255.0,
        int(cleaned[2:4], 16) / 255.0,
        int(cleaned[4:6], 16) / 255.0,
    )


def labels_to_rgb(labels, label_colors=None) -> np.ndarray:
    """纯 NumPy 向量化地将一维整数标签数组映射为 (N, 3) 浮点 RGB 数组。"""
    palette = LABEL_COLORS if label_colors is None else label_colors
    labels_arr = np.asarray(labels, dtype=np.int64).ravel()
    if labels_arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    default_rgb = (
        hex_to_rgb_float(palette[0][1]) if 0 in palette else (0.5, 0.5, 0.5)
    )
    if not palette:
        return np.broadcast_to(
            np.asarray(default_rgb, dtype=np.float64), (labels_arr.size, 3)
        ).copy()

    int_keys = [int(k) for k in palette.keys()]
    min_key = min(int_keys)
    max_key = max(int_keys)

    if max_key - min_key <= 4096:
        span = max_key - min_key + 1
        sentinel_idx = span
        lut = np.empty((span + 1, 3), dtype=np.float64)
        lut[:] = default_rgb
        for key, (_, hex_str) in palette.items():
            lut[int(key) - min_key] = hex_to_rgb_float(hex_str)
        in_range = (labels_arr >= min_key) & (labels_arr <= max_key)
        indices = np.where(in_range, labels_arr - min_key, sentinel_idx)
        return lut[indices]

    colors = np.empty((labels_arr.size, 3), dtype=np.float64)
    colors[:] = default_rgb
    for key, (_, hex_str) in palette.items():
        colors[labels_arr == int(key)] = hex_to_rgb_float(hex_str)
    return colors


def _diagnose_point_cloud_error(file_path: str, fallback_exc: Exception | None = None) -> None:
    """按 1-based 物理行号逐行定位坏行、列数不符、NaN/Inf 或非整数标签并抛出 ValueError。"""
    has_data_line = False
    try:
        with open(file_path, "r", encoding="utf-8-sig") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                content = raw_line.split("#", 1)[0].strip()
                if not content:
                    continue
                has_data_line = True
                cols = content.split()
                if len(cols) != 5:
                    raise ValueError(
                        f"第 {line_no} 行列数错误：点云数据必须正好有 5 列"
                        f"（x y z intensity label），实际为 {len(cols)} 列。"
                    )
                values = []
                for col_idx, token in enumerate(cols, start=1):
                    try:
                        val = float(token)
                    except ValueError as exc:
                        raise ValueError(
                            f"第 {line_no} 行第 {col_idx} 列包含无法解析的数值: {token!r}。"
                        ) from exc
                    if not math.isfinite(val):
                        raise ValueError(
                            f"第 {line_no} 行第 {col_idx} 列包含非法数值（NaN 或 Inf）: {token!r}。"
                        )
                    values.append(val)

                label_val = values[4]
                if math.floor(label_val) != label_val or abs(label_val) > _MAX_SAFE_LABEL_INT:
                    raise ValueError(
                        f"第 {line_no} 行标签列必须为整数（兼容 4 或 4.00000000），"
                        f"实际为 {cols[4]!r}。"
                    )
    except UnicodeDecodeError as exc:
        raise ValueError(f"点云文件不是有效的 UTF-8 文本：{exc}") from exc

    if not has_data_line:
        raise ValueError("点云文件中未找到数据。文件可能为空或仅包含注释。")
    if fallback_exc is not None:
        raise ValueError(f"加载点云失败：{fallback_exc}") from fallback_exc


def load_point_cloud(file_path: str):
    """加载 5 列点云文本（x y z intensity label），支持浮点整数标签并按 1-based 行号报告坏行。"""
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="loadtxt: input contained no data",
                category=UserWarning,
            )
            data = np.loadtxt(
                file_path, comments="#", ndmin=2, encoding="utf-8-sig"
            )
    except (ValueError, UnicodeDecodeError) as exc:
        _diagnose_point_cloud_error(file_path, fallback_exc=exc)
        raise  # pragma: no cover

    if data.size == 0:
        raise ValueError("点云文件中未找到数据。文件可能为空或仅包含注释。")

    if data.ndim != 2 or data.shape[1] != 5:
        _diagnose_point_cloud_error(file_path)

    if not np.isfinite(data).all():
        _diagnose_point_cloud_error(file_path)

    raw_labels = data[:, 4]
    if not (
        (np.floor(raw_labels) == raw_labels)
        & (np.abs(raw_labels) <= _MAX_SAFE_LABEL_INT)
    ).all():
        _diagnose_point_cloud_error(file_path)

    points = data[:, :3]
    intensity = data[:, 3]
    labels = raw_labels.astype(np.int64)

    x_coords = points[:, 0]
    y_coords = points[:, 1]
    z_coords = points[:, 2]
    return x_coords, y_coords, z_coords, labels, intensity, points


def sample_2d_indices(
    n_points: int,
    max_points: int = MAX_2D_RENDER_POINTS,
    seed: int = DOWNSAMPLE_RANDOM_SEED,
) -> np.ndarray:
    """点数超过 max_points 时使用固定随机种子返回无放回抽稀后的升序索引。"""
    if n_points <= max_points:
        return np.arange(n_points, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_points, size=max_points, replace=False)
    chosen.sort()
    return chosen


def format_view_title(view_name: str, suffix: str) -> str:
    """拼接视图标题并消除中文下“俯视图 视图”之类的重复后缀。"""
    clean_name = (view_name or "").strip()
    clean_suffix = (suffix or "").strip()
    if not clean_suffix or clean_name.endswith(clean_suffix):
        return clean_name
    return f"{clean_name} {clean_suffix}"


def render_view(
    x_coords,
    y_coords,
    labels,
    view_name: str,
    save_dir: str,
    i18n_texts: dict,
    max_points: int = MAX_2D_RENDER_POINTS,
    seed: int = DOWNSAMPLE_RANDOM_SEED,
) -> str:
    """使用面向对象 Figure + FigureCanvasAgg 渲染单张二维投影图（无 plt.* 调用）。"""
    os.makedirs(save_dir, exist_ok=True)

    if (
        x_coords is not None
        and y_coords is not None
        and x_coords.size > max_points
    ):
        idx = sample_2d_indices(int(x_coords.size), max_points=max_points, seed=seed)
        x_coords = x_coords[idx]
        y_coords = y_coords[idx]
        if labels is not None and labels.size > max_points:
            labels = labels[idx]

    fig = Figure(figsize=(10, 8), dpi=300)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    if labels is not None and labels.size > 0:
        known_arr = np.array([int(k) for k in LABEL_COLORS.keys()], dtype=np.int64)
        labels_i64 = np.asarray(labels, dtype=np.int64)
        effective_labels = np.where(np.isin(labels_i64, known_arr), labels_i64, 0)
        unique_labels = np.unique(effective_labels)
    else:
        effective_labels = labels
        unique_labels = np.array([], dtype=np.int64)

    for label_id in unique_labels:
        int_label = int(label_id)
        if int_label in LABEL_COLORS:
            label_name, color = LABEL_COLORS[int_label]
            mask = effective_labels == label_id
            ax.scatter(
                x_coords[mask],
                y_coords[mask],
                c=color,
                s=1,
                label=label_name,
                marker=".",
            )

    if unique_labels.size == 0 and (x_coords is not None and x_coords.size > 0):
        ax.scatter(
            x_coords,
            y_coords,
            c=LABEL_COLORS[0][1],
            s=1,
            label=LABEL_COLORS[0][0],
            marker=".",
        )

    ax.axis("equal")
    ax.set_title(
        format_view_title(view_name, i18n_texts.get("view_title_suffix", ""))
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    handles = []
    legend_labels = []
    for label_id, (label_name, color) in sorted(LABEL_COLORS.items()):
        if label_id in unique_labels or (
            unique_labels.size == 0
            and label_id == 0
            and (x_coords is not None and x_coords.size > 0)
        ):
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    label=label_name,
                    markerfacecolor=color,
                    markersize=10,
                )
            )
            legend_labels.append(label_name)

    if handles:
        ax.legend(
            handles,
            legend_labels,
            markerscale=1,
            fontsize=8,
            loc="upper right",
            frameon=True,
        )

    fig.tight_layout()
    file_path = os.path.join(
        save_dir, f'{view_name.lower().replace(" ", "_")}_view.png'
    )
    fig.savefig(file_path, dpi=300)
    return file_path


def export_vlm_image(
    src_path: str,
    save_dir: str,
    view_key: str,
    max_side: int = VLM_MAX_IMAGE_SIDE,
) -> str:
    """用 Pillow 生成长边不超过 max_side 且纯 ASCII 文件名的 *_vlm.png。"""
    os.makedirs(save_dir, exist_ok=True)
    ascii_stem = re.sub(r"[^a-zA-Z0-9_]+", "_", view_key).strip("_").lower()
    if not ascii_stem or not ascii_stem.isascii():
        raise ValueError(f"无法为视图键 {view_key!r} 生成合法 ASCII 文件名。")

    vlm_filename = f"{ascii_stem}_vlm.png"
    vlm_path = os.path.join(save_dir, vlm_filename)

    with Image.open(src_path) as img:
        resized = img.copy()
        if max(resized.size) > max_side:
            resized.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        resized.save(vlm_path, format="PNG")

    return vlm_path


def get_vlm_image_paths(view_paths: dict[str, str]) -> dict[str, str]:
    """提取供 VLM 使用的视图路径字典（优先返回 *_vlm.png）。"""
    result = {}
    for key in ("top", "front", "side"):
        vlm_candidate = view_paths.get(f"{key}_vlm")
        fallback = view_paths.get(key)
        chosen = vlm_candidate or fallback
        if chosen:
            result[key] = chosen
    return result


def render_loaded_point_cloud_views(
    x,
    y,
    z,
    label_data,
    save_dir: str,
    i18n_texts: dict,
    max_points: int = MAX_2D_RENDER_POINTS,
    seed: int = DOWNSAMPLE_RANDOM_SEED,
    vlm_max_side: int = VLM_MAX_IMAGE_SIDE,
    should_cancel=None,
) -> dict[str, str]:
    """对已加载内存的点云数组生成三正交二维视图及 <=1280px ASCII 名 *_vlm.png，支持协作式取消。"""
    if should_cancel is not None and should_cancel():
        return {}
    os.makedirs(save_dir, exist_ok=True)
    paths: dict[str, str] = {}

    if label_data is not None and label_data.size > 0:
        if label_data.size > max_points:
            idx = sample_2d_indices(
                int(label_data.size), max_points=max_points, seed=seed
            )
            x = x[idx]
            y = y[idx]
            z = z[idx]
            label_data = label_data[idx]

        view_specs = (
            ("top", x, y, i18n_texts["top_view_name"]),
            ("front", x, z, i18n_texts["front_view_name"]),
            ("side", y, z, i18n_texts["side_view_name"]),
        )
        for view_key, vx, vy, view_title in view_specs:
            if should_cancel is not None and should_cancel():
                return {}
            paths[view_key] = render_view(
                vx,
                vy,
                label_data,
                view_title,
                save_dir,
                i18n_texts,
                max_points=max_points,
                seed=seed,
            )

        for view_key in ("top", "front", "side"):
            if should_cancel is not None and should_cancel():
                return {}
            paths[f"{view_key}_vlm"] = export_vlm_image(
                paths[view_key], save_dir, view_key, max_side=vlm_max_side
            )

    return paths


def render_point_cloud_views(
    file_path: str,
    save_dir: str,
    i18n_texts: dict,
    max_points: int = MAX_2D_RENDER_POINTS,
    seed: int = DOWNSAMPLE_RANDOM_SEED,
    vlm_max_side: int = VLM_MAX_IMAGE_SIDE,
) -> dict[str, str]:
    """加载点云并生成三正交高清二维视图及 <=1280px ASCII 名 *_vlm.png 缩略图。"""
    os.makedirs(save_dir, exist_ok=True)
    x, y, z, label_data, _, _ = load_point_cloud(file_path)
    return render_loaded_point_cloud_views(
        x,
        y,
        z,
        label_data,
        save_dir,
        i18n_texts,
        max_points=max_points,
        seed=seed,
        vlm_max_side=vlm_max_side,
    )


def consolidate_vlm_output(text_input: str) -> str:
    """整理流式 VLM 输出文本，合并多余单换行并保留标题、列表与段落空行。"""
    if not text_input:
        return ""
    text = text_input.strip()
    text = re.sub(r"\n(?!\s*([#*-]|\d+\.|\n|$))", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
