import os
from pathlib import Path
import sys
from typing import Any, Protocol, cast
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)

try:
    import open3d as o3d
except ImportError:  # 允许无 Open3D 的轻量无头环境导入做 GUI/线程单测
    o3d = None  # type: ignore[assignment]

from PyQt6.QtCore import QPointF, QSettings, Qt, QThread, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QIcon,
    QPainter,
    QPalette,
    QPixmap,
    QPolygonF,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from p2txt_core import (
    CJK_FONT_FALLBACK,
    I18N_TEXTS,
    LABEL_COLORS,
    configure_matplotlib_fonts,
    consolidate_vlm_output as _consolidate_vlm_output,
    get_vlm_image_paths,
    hex_to_rgb_float,
    labels_to_rgb,
    load_point_cloud,
    render_loaded_point_cloud_views,
    render_point_cloud_views,
    render_view,
)

configure_matplotlib_fonts()


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return False


def _safe_disconnect(signal: Any, slot: Any | None = None) -> None:
    try:
        if slot is None:
            signal.disconnect()
        else:
            signal.disconnect(slot)
    except (TypeError, RuntimeError):
        pass


class SignalLike(Protocol):
    def connect(self, slot: Any) -> Any: ...
    def disconnect(self, slot: Any = ...) -> Any: ...
    def emit(self, *args: Any, **kwargs: Any) -> None: ...


class ArrowComboBox(QComboBox):
    """在自定义 QSS 下保持 Fusion 下拉箭头清晰可见的组合框。"""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        arrow_color = self.palette().color(
            QPalette.ColorGroup.Normal
            if self.isEnabled()
            else QPalette.ColorGroup.Disabled,
            QPalette.ColorRole.ButtonText,
        )
        painter.setBrush(QBrush(arrow_color))
        cx = float(self.width()) - 10.0
        cy = float(self.height()) / 2.0
        triangle = QPolygonF(
            [
                QPointF(cx - 4.0, cy - 2.0),
                QPointF(cx + 4.0, cy - 2.0),
                QPointF(cx, cy + 3.0),
            ]
        )
        painter.drawPolygon(triangle)
        painter.end()


class LoadRenderWorker(QThread):
    """后台单次读取点云并调用无头 p2txt_core 渲染二维视图与缩略图（不触碰任何 QWidget/Open3D）。"""

    load_succeeded: SignalLike = pyqtSignal(int, str, object, object, dict)
    load_failed: SignalLike = pyqtSignal(int, str, bool)
    load_cancelled: SignalLike = pyqtSignal(int)

    def __init__(
        self,
        generation: int,
        file_path: str,
        save_dir: str,
        i18n_snapshot: dict[str, str],
    ) -> None:
        super().__init__()
        self.generation = generation
        self.file_path = file_path
        self.save_dir = save_dir
        self.i18n_snapshot = dict(i18n_snapshot)
        self.was_cancelled = False

    def _check_cancelled(self) -> bool:
        if self.isInterruptionRequested():
            self.was_cancelled = True
            return True
        return False

    def run(self) -> None:
        try:
            if self._check_cancelled():
                self.load_cancelled.emit(self.generation)
                return

            x_coords, y_coords, z_coords, labels_data, _intensity, points_for_3d = (
                load_point_cloud(self.file_path)
            )
            if self._check_cancelled():
                self.load_cancelled.emit(self.generation)
                return

            view_paths = render_loaded_point_cloud_views(
                x_coords,
                y_coords,
                z_coords,
                labels_data,
                self.save_dir,
                self.i18n_snapshot,
                should_cancel=self._check_cancelled,
            )
            if self._check_cancelled():
                self.load_cancelled.emit(self.generation)
                return

            self.load_succeeded.emit(
                self.generation,
                self.file_path,
                points_for_3d,
                labels_data,
                view_paths,
            )
        except ValueError as ve:
            if self._check_cancelled():
                self.load_cancelled.emit(self.generation)
                return
            self.load_failed.emit(self.generation, str(ve), True)
        except Exception as exc:
            if self._check_cancelled():
                self.load_cancelled.emit(self.generation)
                return
            self.load_failed.emit(self.generation, str(exc), False)


class ApiWorker(QThread):
    """后台调用 DashScope 多模态接口，仅依赖 QThread 原生单次 finished 信号并支持协作式中断。"""

    result_ready: SignalLike = pyqtSignal(str)
    error_occurred: SignalLike = pyqtSignal(str)

    def __init__(
        self,
        api_key: str,
        image_paths: dict[str, str],
        system_prompt_text: str,
        user_prompt_text: str,
    ) -> None:
        super().__init__()
        self.api_key = api_key
        self.image_paths = dict(image_paths) if image_paths else {}
        self.system_prompt_text = system_prompt_text
        self.user_prompt_text = user_prompt_text
        self.had_error = False
        self.was_interrupted = False

    def _check_interrupted(self) -> bool:
        if self.isInterruptionRequested():
            self.was_interrupted = True
            return True
        return False

    def _emit_error(self, message: str) -> None:
        self.had_error = True
        self.error_occurred.emit(message)

    def run(self) -> None:
        if self._check_interrupted():
            return

        try:
            import dashscope
            from dashscope.api_entities.dashscope_response import Role
        except ImportError:
            self._emit_error("未安装Dashscope SDK。请安装：pip install dashscope")
            return

        try:
            resolved_views = get_vlm_image_paths(self.image_paths)
            if not resolved_views:
                self._emit_error(
                    "无可用于VLM分析的二维视图（点云可能无标签、无数据或视图生成失败）。"
                )
                return

            content_for_api: list[dict[str, str]] = []
            for view_type in ("front", "side", "top"):
                if self._check_interrupted():
                    return
                path = resolved_views.get(view_type)
                if path and os.path.exists(path):
                    content_for_api.append(
                        {"image": Path(path).resolve().as_uri()}
                    )
                else:
                    self._emit_error(
                        f"{view_type}视图的图片路径缺失或无效，无法进行VLM分析。路径: {path}"
                    )
                    return

            if not any("image" in item for item in content_for_api):
                self._emit_error("检查路径后未找到可用于VLM分析的有效图片内容。")
                return

            content_for_api.append({"text": self.user_prompt_text})
            messages = [
                {
                    "role": Role.SYSTEM,
                    "content": [{"text": self.system_prompt_text}],
                },
                {"role": Role.USER, "content": content_for_api},
            ]
            if self._check_interrupted():
                return

            responses = dashscope.MultiModalConversation.call(
                api_key=self.api_key,
                model="qwen-vl-max",
                messages=messages,
                stream=True,
                incremental_output=True,
            )
            for response in responses:
                if self._check_interrupted():
                    return
                if response.status_code == 200:
                    text_content = ""
                    if (
                        response.output
                        and response.output.choices
                        and len(response.output.choices) > 0
                    ):
                        choice = response.output.choices[0]
                        if (
                            choice.message
                            and choice.message.content
                            and len(choice.message.content) > 0
                        ):
                            for part in choice.message.content:
                                if "text" in part:
                                    text_content += part.get("text", "")
                    if text_content and not self._check_interrupted():
                        self.result_ready.emit(text_content)
                else:
                    error_detail = (
                        f"Code: {response.code}, Message: {response.message}"
                    )
                    if hasattr(response, "request_id"):
                        error_detail += f", Request ID: {response.request_id}"
                    self._emit_error(f"Dashscope API错误: {error_detail}")
                    return
        except Exception as exc:
            if self._check_interrupted():
                return
            import traceback

            error_trace = traceback.format_exc()
            print(f"Dashscope API调用异常：{exc}\n{error_trace}")
            self._emit_error(f"Dashscope API调用处理失败: {exc}")


MORANDI_LIGHT = {
    "bg": "#EAE0D5",
    "bg_alt": "#DCD0C0",
    "fg": "#5D5C61",
    "accent": "#B6A693",
    "button": "#C9B7A8",
    "button_fg": "#4A4A48",
    "border": "#A99A8D",
    "text_area_bg": "#F5F5F5",
    "placeholder": "#8B8580",
}
MORANDI_DARK = {
    "bg": "#3C3F41",
    "bg_alt": "#4A4E51",
    "fg": "#E0E0E0",
    "accent": "#6E7F80",
    "button": "#5A5E61",
    "button_fg": "#E0E0E0",
    "border": "#2A2D2F",
    "text_area_bg": "#2B2B2B",
    "placeholder": "#8E9396",
}


class PointCloudAnalyzerApp(QMainWindow):
    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self.settings = (
            settings
            if settings is not None
            else QSettings("MyCompany", "PointCloudAnalyzer")
        )
        self.point_cloud_file: str | None = None
        self.loaded_point_cloud_data_for_3d: tuple[np.ndarray, np.ndarray] | None = None
        self.generated_view_paths: dict[str, str] = {}
        self.vlm_view_paths: dict[str, str] = {}
        self.original_pixmaps: dict[str, QPixmap] = {}
        self.raw_vlm_output_buffer = ""

        self._load_generation = 0
        self.load_worker: LoadRenderWorker | None = None
        self._load_progress_dialog: QProgressDialog | None = None
        self.api_worker: ApiWorker | None = None
        self._api_had_error = False
        self._retired_workers: list[QThread] = []

        self.load_settings()
        self.output_views_dir = os.path.join(
            os.getcwd(), self.i18n.get("output_dir_name", "output_views")
        )

        self.initUI()

        if not os.path.exists(self.output_views_dir):
            os.makedirs(self.output_views_dir, exist_ok=True)

    def load_settings(self) -> None:
        icon_path = Path(__file__).with_name("ico.png")
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))

        lang_val = str(self.settings.value("language", "zh") or "zh")
        self.current_lang = lang_val if lang_val in I18N_TEXTS else "zh"
        self.i18n = I18N_TEXTS[self.current_lang]

        theme_name = str(self.settings.value("theme", "light") or "light")
        self.current_theme = (
            MORANDI_DARK if theme_name == "dark" else MORANDI_LIGHT
        )

        self.remember_api_key_default = _to_bool(
            self.settings.value("remember_api_key", False)
        )
        if self.remember_api_key_default:
            self.api_key_input_default = str(
                self.settings.value("api_key", "") or ""
            )
        else:
            self.settings.remove("api_key")
            self.settings.sync()
            self.api_key_input_default = ""

    def save_settings(self) -> None:
        self.settings.setValue("language", self.current_lang)
        self.settings.setValue(
            "theme",
            "dark" if self.current_theme == MORANDI_DARK else "light",
        )
        remember = (
            hasattr(self, "remember_key_checkbox")
            and self.remember_key_checkbox.isChecked()
        )
        self.settings.setValue("remember_api_key", remember)
        if (
            remember
            and hasattr(self, "api_key_input")
            and self.api_key_input.text().strip()
        ):
            self.settings.setValue("api_key", self.api_key_input.text().strip())
        else:
            self.settings.remove("api_key")
        self.settings.sync()

    def _on_remember_key_toggled(self, checked: bool) -> None:
        if not checked:
            self.settings.remove("api_key")
        self.save_settings()

    def _refresh_api_key_placeholder(self) -> None:
        if not hasattr(self, "api_key_input"):
            return
        env_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if env_key and not self.api_key_input.text().strip():
            self.api_key_input.setPlaceholderText(
                self.i18n.get(
                    "env_api_key_detected_placeholder",
                    "Using DASHSCOPE_API_KEY from env",
                )
            )
            self.api_key_input.setToolTip(
                self.i18n.get("env_api_key_hint", "")
            )
        else:
            self.api_key_input.setPlaceholderText("sk-xxxxxxxxxxxx")
            self.api_key_input.setToolTip("")

    def resolve_api_key(self) -> str:
        """按「输入框非空 → 环境变量 DASHSCOPE_API_KEY → 已存配置」顺序解析密钥。"""
        typed = self.api_key_input.text().strip()
        if typed:
            return typed
        env_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if env_key:
            return env_key
        saved = str(self.settings.value("api_key", "") or "").strip()
        if saved:
            return saved
        return ""

    def initUI(self) -> None:
        self.setGeometry(100, 100, 1200, 700)
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        top_controls_layout = QHBoxLayout()

        self.lang_label_widget = QLabel()
        top_controls_layout.addWidget(self.lang_label_widget)

        self.lang_combo = ArrowComboBox()
        self.lang_combo.addItem("中文", "zh")
        self.lang_combo.addItem("English", "en")
        current_idx = self.lang_combo.findData(self.current_lang)
        if current_idx != -1:
            self.lang_combo.setCurrentIndex(current_idx)
        cast(SignalLike, self.lang_combo.currentIndexChanged).connect(
            self.change_language
        )
        top_controls_layout.addWidget(self.lang_combo)

        self.api_key_label = QLabel()
        top_controls_layout.addWidget(self.api_key_label)

        self.api_key_input = QLineEdit()
        if self.api_key_input_default:
            self.api_key_input.setText(self.api_key_input_default)
        self.api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_input.setMinimumWidth(220)
        cast(SignalLike, self.api_key_input.textChanged).connect(
            lambda _text: self._refresh_api_key_placeholder()
        )
        top_controls_layout.addWidget(self.api_key_input)

        self.remember_key_checkbox = QCheckBox()
        self.remember_key_checkbox.setChecked(self.remember_api_key_default)
        cast(SignalLike, self.remember_key_checkbox.toggled).connect(
            self._on_remember_key_toggled
        )
        top_controls_layout.addWidget(self.remember_key_checkbox)

        self.dark_mode_button = QPushButton()
        cast(SignalLike, self.dark_mode_button.clicked).connect(
            self.toggle_dark_mode
        )
        top_controls_layout.addWidget(self.dark_mode_button)
        top_controls_layout.addStretch(1)
        main_layout.addLayout(top_controls_layout)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        left_pane = QWidget()
        left_layout = QVBoxLayout(left_pane)
        self.view_tabs = QTabWidget()

        initial_2d_placeholder = self.i18n.get(
            "views_placeholder", "Load a point cloud to generate views."
        )
        self.top_view_label = QLabel(initial_2d_placeholder)
        self.top_view_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.top_view_label.setScaledContents(True)
        self.top_view_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )
        self.front_view_label = QLabel(initial_2d_placeholder)
        self.front_view_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.front_view_label.setScaledContents(True)
        self.front_view_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )
        self.side_view_label = QLabel(initial_2d_placeholder)
        self.side_view_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.side_view_label.setScaledContents(True)
        self.side_view_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )

        self.view_tabs.addTab(self.top_view_label, "")
        self.view_tabs.addTab(self.front_view_label, "")
        self.view_tabs.addTab(self.side_view_label, "")

        self.threed_view_widget = QWidget()
        threed_view_layout = QVBoxLayout(self.threed_view_widget)
        threed_view_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.threed_placeholder_label = QLabel(
            self.i18n.get(
                "threed_placeholder",
                "Load point cloud and click 'Launch 3D Viewer'",
            )
        )
        self.threed_placeholder_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        threed_view_layout.addWidget(self.threed_placeholder_label)

        self.launch_3d_button = QPushButton()
        cast(SignalLike, self.launch_3d_button.clicked).connect(
            self.launch_3d_viewer_action
        )
        self.launch_3d_button.setEnabled(False)
        threed_view_layout.addWidget(
            self.launch_3d_button, alignment=Qt.AlignmentFlag.AlignCenter
        )
        threed_view_layout.addStretch(1)

        self.view_tabs.addTab(self.threed_view_widget, "")

        left_layout.addWidget(self.view_tabs)
        self.splitter.addWidget(left_pane)

        right_pane = QWidget()
        right_layout = QVBoxLayout(right_pane)
        self.output_label = QLabel()
        right_layout.addWidget(self.output_label)
        self.api_output_text = QTextEdit()
        self.api_output_text.setReadOnly(True)
        right_layout.addWidget(self.api_output_text)
        self.splitter.addWidget(right_pane)
        self.splitter.setSizes([self.width() // 2, self.width() // 2])
        main_layout.addWidget(self.splitter)

        bottom_buttons_layout = QHBoxLayout()
        self.load_button = QPushButton()
        cast(SignalLike, self.load_button.clicked).connect(
            self.load_point_cloud_action
        )
        bottom_buttons_layout.addWidget(self.load_button)

        self.analyze_button = QPushButton()
        cast(SignalLike, self.analyze_button.clicked).connect(
            self.analyze_scene_action
        )
        self.analyze_button.setEnabled(False)
        bottom_buttons_layout.addWidget(self.analyze_button)

        self.clear_button = QPushButton()
        cast(SignalLike, self.clear_button.clicked).connect(
            self.clear_all_action
        )
        bottom_buttons_layout.addWidget(self.clear_button)
        main_layout.addLayout(bottom_buttons_layout)

        self.apply_theme()
        self.update_language_ui()
        self.statusBar().showMessage(self.i18n["status_ready"])

    def update_language_ui(self) -> None:
        self.i18n = I18N_TEXTS[self.current_lang]
        self.setWindowTitle(self.i18n["window_title"])
        self.lang_label_widget.setText(self.i18n["language_select_label"])
        self.api_key_label.setText(self.i18n["api_key_label"])
        self.remember_key_checkbox.setText(
            self.i18n["remember_key_checkbox"]
        )
        self._refresh_api_key_placeholder()

        if self.current_theme == MORANDI_LIGHT:
            self.dark_mode_button.setText(self.i18n["dark_mode_button"])
        else:
            self.dark_mode_button.setText(self.i18n["light_mode_button"])

        self.view_tabs.setTabText(0, self.i18n["top_view_name"])
        self.view_tabs.setTabText(1, self.i18n["front_view_name"])
        self.view_tabs.setTabText(2, self.i18n["side_view_name"])
        self.view_tabs.setTabText(3, self.i18n["threed_view_tab_label"])

        placeholder_2d_text = self.i18n.get(
            "views_placeholder", "Load a point cloud to generate views."
        )
        if (
            self.top_view_label.pixmap() is None
            or self.top_view_label.pixmap().isNull()
        ):
            self.top_view_label.setText(placeholder_2d_text)
        if (
            self.front_view_label.pixmap() is None
            or self.front_view_label.pixmap().isNull()
        ):
            self.front_view_label.setText(placeholder_2d_text)
        if (
            self.side_view_label.pixmap() is None
            or self.side_view_label.pixmap().isNull()
        ):
            self.side_view_label.setText(placeholder_2d_text)

        if hasattr(self, "threed_placeholder_label"):
            self.threed_placeholder_label.setText(
                self.i18n.get("threed_placeholder", "Load point cloud...")
            )
        if hasattr(self, "launch_3d_button"):
            self.launch_3d_button.setText(
                self.i18n.get("launch_3d_button", "Launch 3D Viewer")
            )

        self.output_label.setText(self.i18n["output_label"])
        self.load_button.setText(self.i18n["load_button"])
        self.analyze_button.setText(self.i18n["analyze_button"])
        self.clear_button.setText(self.i18n["clear_button"])

        current_status_key_stem = self.statusBar().currentMessage()
        is_status_ready = any(
            current_status_key_stem == I18N_TEXTS[lang_key]["status_ready"]
            for lang_key in I18N_TEXTS
        )
        if is_status_ready:
            self.statusBar().showMessage(self.i18n["status_ready"])

        self.output_views_dir = os.path.join(
            os.getcwd(), self.i18n.get("output_dir_name", "output_views")
        )
        if not os.path.exists(self.output_views_dir):
            os.makedirs(self.output_views_dir, exist_ok=True)

    def change_language(self, index: int) -> None:
        selected_lang_code = self.lang_combo.itemData(index)
        if selected_lang_code and selected_lang_code != self.current_lang:
            self.current_lang = selected_lang_code
            self.update_language_ui()
            self.apply_theme()
            self.save_settings()

    def apply_theme(self) -> None:
        palette = QPalette()
        palette.setColor(
            QPalette.ColorRole.Window, QColor(self.current_theme["bg"])
        )
        palette.setColor(
            QPalette.ColorRole.WindowText, QColor(self.current_theme["fg"])
        )
        palette.setColor(
            QPalette.ColorRole.Base, QColor(self.current_theme["text_area_bg"])
        )
        palette.setColor(
            QPalette.ColorRole.AlternateBase,
            QColor(self.current_theme["bg_alt"]),
        )
        palette.setColor(
            QPalette.ColorRole.ToolTipBase, QColor(self.current_theme["bg"])
        )
        palette.setColor(
            QPalette.ColorRole.ToolTipText, QColor(self.current_theme["fg"])
        )
        palette.setColor(
            QPalette.ColorRole.Text, QColor(self.current_theme["fg"])
        )
        palette.setColor(
            QPalette.ColorRole.PlaceholderText,
            QColor(self.current_theme.get("placeholder", "#888888")),
        )
        palette.setColor(
            QPalette.ColorRole.Button, QColor(self.current_theme["button"])
        )
        palette.setColor(
            QPalette.ColorRole.ButtonText,
            QColor(self.current_theme["button_fg"]),
        )
        palette.setColor(QPalette.ColorRole.BrightText, QColor("#ff0000"))
        palette.setColor(
            QPalette.ColorRole.Link, QColor(self.current_theme["accent"])
        )
        palette.setColor(
            QPalette.ColorRole.Highlight, QColor(self.current_theme["accent"])
        )

        q_accent_color_for_highlight = QColor(self.current_theme["accent"])
        if q_accent_color_for_highlight.lightnessF() < 0.5:
            palette.setColor(
                QPalette.ColorRole.HighlightedText,
                QColor(MORANDI_LIGHT["fg"]),
            )
        else:
            palette.setColor(
                QPalette.ColorRole.HighlightedText,
                QColor(MORANDI_DARK["fg"]),
            )

        self.setPalette(palette)
        app_inst = QApplication.instance()
        if app_inst is not None:
            cast(QApplication, app_inst).setPalette(palette)

        fg_color = self.current_theme["fg"]
        bg_color = self.current_theme["bg"]
        bg_alt_color = self.current_theme["bg_alt"]
        text_area_bg_color = self.current_theme["text_area_bg"]
        button_color = self.current_theme["button"]
        button_fg_color = self.current_theme["button_fg"]
        border_color = self.current_theme["border"]
        accent_color = self.current_theme["accent"]

        q_accent_color = QColor(accent_color)
        pressed_button_bg = (
            q_accent_color.darker(120).name()
            if q_accent_color.isValid()
            else accent_color
        )

        q_fg_color_obj = QColor(fg_color)
        disabled_fg_color = (
            q_fg_color_obj.lighter(145).name()
            if self.current_theme == MORANDI_LIGHT
            else q_fg_color_obj.darker(145).name()
        )
        if not q_fg_color_obj.isValid():
            disabled_fg_color = fg_color

        disabled_bg_color = (
            QColor(button_color).lighter(112).name()
            if self.current_theme == MORANDI_LIGHT
            else QColor(button_color).darker(115).name()
        )
        if not QColor(button_color).isValid():
            disabled_bg_color = bg_alt_color

        disabled_border_color = (
            QColor(border_color).lighter(110).name()
            if QColor(border_color).isValid()
            else border_color
        )
        checkbox_border_color = (
            "#7A8288" if self.current_theme == MORANDI_DARK else border_color
        )
        highlighted_text_color_on_accent_str = palette.color(
            QPalette.ColorRole.HighlightedText
        ).name()

        common_style = f"""
            QMainWindow {{ background-color: {bg_color}; }}
            QWidget {{ color: {fg_color}; font-size: 10pt; }}
            QFrame {{ background-color: {bg_color}; }}
            QLabel {{ color: {fg_color}; background-color: transparent; }}
            QCheckBox {{
                color: {fg_color};
                background-color: transparent;
                spacing: 5px;
                padding: 2px 4px;
            }}
            QCheckBox::indicator {{
                width: 15px;
                height: 15px;
                border: 1px solid {checkbox_border_color};
                border-radius: 3px;
                background-color: {text_area_bg_color};
            }}
            QCheckBox::indicator:checked {{
                background-color: {accent_color};
                border: 1px solid {checkbox_border_color};
            }}
            QPushButton {{
                background-color: {button_color};
                color: {button_fg_color};
                border: 1px solid {border_color};
                padding: 5px 10px;
                min-height: 20px;
                border-radius: 3px;
            }}
            QPushButton:hover {{ background-color: {accent_color}; }}
            QPushButton:pressed {{ background-color: {pressed_button_bg}; }}
            QPushButton:disabled {{
                background-color: {disabled_bg_color};
                color: {disabled_fg_color};
                border: 1px solid {disabled_border_color};
            }}
            QLineEdit, QTextEdit {{
                background-color: {text_area_bg_color};
                color: {fg_color};
                border: 1px solid {border_color};
                padding: 3px 5px;
                border-radius: 3px;
                selection-background-color: {accent_color};
                selection-color: {highlighted_text_color_on_accent_str};
            }}
            QTabWidget::pane {{
                border: 1px solid {border_color};
                background-color: {bg_alt_color};
                border-top-right-radius: 3px;
                border-bottom-left-radius: 3px;
                border-bottom-right-radius: 3px;
            }}
            QTabWidget > QWidget {{ background-color: {bg_alt_color}; }}
            QTabWidget > QWidget > QLabel {{ background-color: {bg_alt_color}; }}
            QTabBar::tab {{
                background: {button_color};
                color: {button_fg_color};
                border: 1px solid {border_color};
                border-bottom: none;
                padding: 6px 12px;
                border-top-left-radius: 3px;
                border-top-right-radius: 3px;
            }}
            QTabBar::tab:selected {{
                background: {bg_alt_color};
                color: {fg_color};
            }}
            QTabBar::tab:!selected:hover {{ background: {accent_color}; }}
            QSplitter::handle {{ background-color: {border_color}; }}
            QSplitter::handle:horizontal {{ width: 3px; margin: 1px 0; }}
            QSplitter::handle:vertical {{ height: 3px; margin: 0 1px; }}
            QComboBox {{
                border: 1px solid {border_color};
                padding: 3px 24px 3px 8px;
                background-color: {button_color};
                color: {button_fg_color};
                border-radius: 3px;
                selection-background-color: {accent_color};
                selection-color: {highlighted_text_color_on_accent_str};
            }}
            QComboBox:editable {{ background: {text_area_bg_color}; }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 20px;
                border-left-width: 1px;
                border-left-color: {border_color};
                border-left-style: solid;
                border-top-right-radius: 3px;
                border-bottom-right-radius: 3px;
            }}
            QComboBox::down-arrow {{
                width: 0px;
                height: 0px;
                border: none;
            }}
            QComboBox QAbstractItemView {{
                border: 1px solid {border_color};
                background-color: {text_area_bg_color};
                color: {fg_color};
                selection-background-color: {accent_color};
                selection-color: {highlighted_text_color_on_accent_str};
            }}
            QStatusBar {{ background-color: {bg_alt_color}; color: {fg_color}; }}
            QMessageBox, QProgressDialog {{ background-color: {bg_color}; color: {fg_color}; }}
            QMessageBox QLabel, QProgressDialog QLabel {{ color: {fg_color}; background-color: transparent; }}
        """
        self.setStyleSheet(common_style)

        if hasattr(self, "dark_mode_button") and hasattr(self, "i18n"):
            if self.current_theme == MORANDI_LIGHT:
                self.dark_mode_button.setText(
                    self.i18n.get("dark_mode_button", "Switch to Dark Mode")
                )
            else:
                self.dark_mode_button.setText(
                    self.i18n.get("light_mode_button", "Switch to Light Mode")
                )

        if hasattr(self, "view_tabs"):
            self.view_tabs.update()
        if hasattr(self, "top_view_label"):
            self.top_view_label.update()
        if hasattr(self, "front_view_label"):
            self.front_view_label.update()
        if hasattr(self, "side_view_label"):
            self.side_view_label.update()
        if hasattr(self, "lang_combo"):
            self.lang_combo.update()
        if hasattr(self, "threed_view_widget"):
            self.threed_view_widget.setStyleSheet(
                f"background-color: {self.current_theme['bg_alt']};"
            )
            self.threed_placeholder_label.setPalette(palette)

    def toggle_dark_mode(self, checked: bool = False) -> None:
        if self.current_theme == MORANDI_LIGHT:
            self.current_theme = MORANDI_DARK
        else:
            self.current_theme = MORANDI_LIGHT
        self.apply_theme()
        self.save_settings()

    def _retire_worker(self, worker: QThread | None) -> None:
        if worker is None:
            return
        if worker.isRunning():
            if worker not in self._retired_workers:
                self._retired_workers.append(worker)
                worker.finished.connect(
                    lambda w=worker: self._cleanup_retired_worker(w)
                )
            worker.requestInterruption()

    def _cleanup_retired_worker(self, worker: QThread) -> None:
        if worker in self._retired_workers:
            self._retired_workers.remove(worker)

    def _close_load_progress(self) -> None:
        dlg = self._load_progress_dialog
        self._load_progress_dialog = None
        if dlg is not None:
            _safe_disconnect(dlg.canceled, self.cancel_point_cloud_load)
            dlg.close()
            dlg.deleteLater()

    def load_point_cloud_action(self, checked: bool = False) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            self.i18n["load_button"],
            "",
            "Text Files (*.txt);;All Files (*)",
        )
        if file_path:
            self.start_point_cloud_load(file_path)

    def start_point_cloud_load(self, file_path: str) -> LoadRenderWorker:
        """启动带代数防串扰与协作取消的后台点云加载与渲染任务。"""
        self._load_generation += 1
        generation = self._load_generation

        if self.load_worker is not None:
            _safe_disconnect(self.load_worker.load_succeeded, self._on_load_succeeded)
            _safe_disconnect(self.load_worker.load_failed, self._on_load_failed)
            _safe_disconnect(self.load_worker.load_cancelled, self._on_load_cancelled)
            self._retire_worker(self.load_worker)
            self.load_worker = None

        self._close_load_progress()

        self.statusBar().showMessage(
            self.i18n["status_loading_file"].format(
                file_path=os.path.basename(file_path)
            )
        )
        self.load_button.setEnabled(False)
        self.analyze_button.setEnabled(False)

        progress = QProgressDialog(
            self.i18n["status_generating_views"],
            self.i18n.get("cancel_button", "Cancel"),
            0,
            0,
            self,
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setWindowTitle(self.i18n.get("progress_title", "Processing"))
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        cast(SignalLike, progress.canceled).connect(
            self.cancel_point_cloud_load
        )
        self._load_progress_dialog = progress
        progress.show()

        worker = LoadRenderWorker(
            generation=generation,
            file_path=file_path,
            save_dir=self.output_views_dir,
            i18n_snapshot=dict(self.i18n),
        )
        worker.load_succeeded.connect(self._on_load_succeeded)
        worker.load_failed.connect(self._on_load_failed)
        worker.load_cancelled.connect(self._on_load_cancelled)
        self.load_worker = worker
        worker.start()
        return worker

    def cancel_point_cloud_load(self) -> None:
        """取消当前后台点云加载，递增加载代数防止旧线程晚到信号污染界面。"""
        self._load_generation += 1
        if self.load_worker is not None:
            self._retire_worker(self.load_worker)
            self.load_worker = None
        self._close_load_progress()
        self.load_button.setEnabled(True)
        self.analyze_button.setEnabled(bool(self.generated_view_paths))
        self.statusBar().showMessage(
            self.i18n.get("status_load_cancelled", self.i18n["status_ready"])
        )

    def _on_load_succeeded(
        self,
        generation: int,
        file_path: str,
        points_for_3d: np.ndarray,
        labels_data: np.ndarray,
        view_paths: dict[str, str],
    ) -> None:
        if generation != self._load_generation:
            return

        self._close_load_progress()
        self.load_worker = None
        self.load_button.setEnabled(True)

        self.point_cloud_file = file_path
        self.loaded_point_cloud_data_for_3d = (points_for_3d, labels_data)

        can_launch_3d = points_for_3d is not None and points_for_3d.size > 0
        self.launch_3d_button.setEnabled(can_launch_3d)

        self.generated_view_paths = dict(view_paths)
        self.vlm_view_paths = get_vlm_image_paths(self.generated_view_paths)
        self._load_and_display_original_views()

        can_analyze = bool(self.vlm_view_paths)
        self.analyze_button.setEnabled(can_analyze)

        if can_analyze:
            status_msg = self.i18n["status_views_generated"]
        elif can_launch_3d:
            status_msg = self.i18n["status_views_skipped"]
        else:
            status_msg = self.i18n["status_ready"]

        self.api_output_text.clear()
        self.raw_vlm_output_buffer = ""
        self.statusBar().showMessage(status_msg)

    def _on_load_failed(
        self, generation: int, error_message: str, is_value_error: bool
    ) -> None:
        if generation != self._load_generation:
            return

        self._close_load_progress()
        self.load_worker = None
        self.load_button.setEnabled(True)

        if is_value_error:
            msg = self.i18n["error_loading_point_cloud"].format(
                error=error_message
            )
        else:
            msg = self.i18n.get(
                "error_processing_file", "Error processing file: {error}"
            ).format(error=error_message)

        QMessageBox.critical(self, self.i18n["error_title"], msg)
        self.clear_all_action()

    def _on_load_cancelled(self, generation: int) -> None:
        if generation != self._load_generation:
            return
        self._close_load_progress()
        self.load_worker = None
        self.load_button.setEnabled(True)
        self.analyze_button.setEnabled(bool(self.generated_view_paths))
        self.statusBar().showMessage(
            self.i18n.get("status_load_cancelled", self.i18n["status_ready"])
        )

    def launch_3d_viewer_action(self, checked: bool = False) -> None:
        if (
            not self.loaded_point_cloud_data_for_3d
            or self.loaded_point_cloud_data_for_3d[0] is None
            or self.loaded_point_cloud_data_for_3d[0].size == 0
        ):
            QMessageBox.warning(
                self, self.i18n["error_title"], self.i18n["error_no_file"]
            )
            return

        if o3d is None:
            QMessageBox.critical(
                self,
                self.i18n["error_title"],
                self.i18n["error_launching_3d"].format(
                    error="Open3D is not installed."
                ),
            )
            return

        points, labels = self.loaded_point_cloud_data_for_3d

        try:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)

            default_color_rgb = (
                hex_to_rgb_float(LABEL_COLORS[0][1])
                if 0 in LABEL_COLORS
                else (0.5, 0.5, 0.5)
            )
            if labels is not None and labels.size > 0:
                if len(labels) == len(points):
                    colors = labels_to_rgb(labels, LABEL_COLORS)
                    pcd.colors = o3d.utility.Vector3dVector(colors)
                else:
                    print(
                        f"警告: 点数 ({len(points)}) 与标签数 ({len(labels)}) 不匹配。使用默认颜色进行3D视图。"
                    )
                    pcd.paint_uniform_color(default_color_rgb)
            else:
                pcd.paint_uniform_color(default_color_rgb)

            vis = o3d.visualization.Visualizer()
            vis.create_window(
                window_name=self.i18n.get(
                    "threed_view_tab_label", "3D Point Cloud Viewer"
                ),
                width=800,
                height=600,
            )
            vis.add_geometry(cast(Any, pcd))
            opt = vis.get_render_option()
            opt.background_color = np.asarray(
                QColor(self.current_theme["bg_alt"]).getRgbF()[:3]
            )
            opt.point_size = 2.0
            vis.run()
            vis.destroy_window()

        except Exception as exc:
            QMessageBox.critical(
                self,
                self.i18n["error_title"],
                self.i18n["error_launching_3d"].format(error=str(exc)),
            )
            print(f"Error in 3D viewer: {exc}")
            import traceback

            traceback.print_exc()

    def _load_and_display_original_views(self) -> None:
        self.original_pixmaps.clear()
        placeholder_text = self.i18n.get(
            "views_placeholder", "View not available."
        )
        error_img_text = self.i18n.get(
            "error_loading_image", "Error loading image."
        )
        paths_and_labels = [
            (self.generated_view_paths.get("top"), self.top_view_label, "top"),
            (
                self.generated_view_paths.get("front"),
                self.front_view_label,
                "front",
            ),
            (
                self.generated_view_paths.get("side"),
                self.side_view_label,
                "side",
            ),
        ]
        for path, label_widget, key in paths_and_labels:
            if path and os.path.exists(path):
                pixmap = QPixmap(path)
                if not pixmap.isNull():
                    self.original_pixmaps[key] = pixmap
                    label_widget.setPixmap(
                        pixmap.scaled(
                            label_widget.size(),
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    )
                else:
                    label_widget.setPixmap(QPixmap())
                    label_widget.setText(error_img_text + f"\nPath: {path}")
            else:
                label_widget.setPixmap(QPixmap())
                label_widget.setText(placeholder_text)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        for key, pixmap in self.original_pixmaps.items():
            if key == "top":
                label_widget = self.top_view_label
            elif key == "front":
                label_widget = self.front_view_label
            elif key == "side":
                label_widget = self.side_view_label
            else:
                continue
            if (
                not pixmap.isNull()
                and label_widget.width() > 0
                and label_widget.height() > 0
            ):
                label_widget.setPixmap(
                    pixmap.scaled(
                        label_widget.size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )

    def analyze_scene_action(self, checked: bool = False) -> None:
        vlm_paths = (
            dict(self.vlm_view_paths)
            if self.vlm_view_paths
            else get_vlm_image_paths(self.generated_view_paths)
        )
        if not vlm_paths:
            QMessageBox.warning(
                self,
                self.i18n["error_title"],
                self.i18n.get(
                    "error_no_2d_views_for_vlm",
                    "No 2D views available for VLM analysis. Please ensure point cloud has labels/data and views were generated.",
                ),
            )
            return
        if not self.original_pixmaps:
            QMessageBox.warning(
                self,
                self.i18n["error_title"],
                self.i18n.get(
                    "error_no_images_loaded",
                    "No images loaded to analyze. Please check view generation.",
                ),
            )
            return

        api_key = self.resolve_api_key()
        if not api_key:
            QMessageBox.warning(
                self, self.i18n["error_title"], self.i18n["error_no_api_key"]
            )
            return

        self.statusBar().showMessage(self.i18n["status_analyzing"])
        self.api_output_text.clear()
        self.raw_vlm_output_buffer = ""
        self._api_had_error = False
        self.analyze_button.setEnabled(False)
        self.load_button.setEnabled(False)
        self.clear_button.setEnabled(False)
        system_prompt = self.i18n["system_prompt"]
        user_prompt = self.i18n["user_prompt"]

        self.api_worker = ApiWorker(
            api_key, vlm_paths, system_prompt, user_prompt
        )
        self.api_worker.result_ready.connect(self.append_api_result)
        self.api_worker.error_occurred.connect(self.handle_api_error)
        self.api_worker.finished.connect(self.on_api_finished)
        self.api_worker.start()

    def consolidate_vlm_output(self, text_input: str) -> str:
        return _consolidate_vlm_output(text_input)

    def append_api_result(self, partial_result: str) -> None:
        self.raw_vlm_output_buffer += partial_result
        self.api_output_text.insertPlainText(partial_result)
        self.api_output_text.moveCursor(QTextCursor.MoveOperation.End)
        self.statusBar().showMessage(self.i18n["status_analysis_partial"])

    def handle_api_error(self, error_message: str) -> None:
        self._api_had_error = True
        QMessageBox.critical(self, self.i18n["error_title"], error_message)
        if self.raw_vlm_output_buffer:
            final_text = self.consolidate_vlm_output(self.raw_vlm_output_buffer)
            self.api_output_text.setMarkdown(final_text)
            self.api_output_text.moveCursor(QTextCursor.MoveOperation.End)
        else:
            self.api_output_text.clear()

        self.statusBar().showMessage(self.i18n["status_ready"])
        self.load_button.setEnabled(True)
        self.clear_button.setEnabled(True)
        self.analyze_button.setEnabled(bool(self.generated_view_paths))

    def on_api_finished(self) -> None:
        worker = self.api_worker
        was_interrupted = worker is not None and (
            worker.was_interrupted or worker.isInterruptionRequested()
        )
        had_error = self._api_had_error or (
            worker is not None and worker.had_error
        )

        self.analyze_button.setEnabled(bool(self.generated_view_paths))
        self.load_button.setEnabled(True)
        self.clear_button.setEnabled(True)

        if had_error or was_interrupted:
            if was_interrupted and not had_error:
                self.statusBar().showMessage(self.i18n["status_ready"])
            return

        final_text = self.consolidate_vlm_output(self.raw_vlm_output_buffer)
        self.api_output_text.setMarkdown(final_text)
        self.api_output_text.moveCursor(QTextCursor.MoveOperation.End)

        if not self.api_output_text.toPlainText().strip():
            self.statusBar().showMessage(self.i18n["status_ready"])
        else:
            self.statusBar().showMessage(self.i18n["status_analysis_complete"])
        self.save_settings()

    def clear_views(self) -> None:
        placeholder_text = self.i18n.get(
            "views_placeholder", "Load a point cloud to generate views."
        )
        self.top_view_label.setPixmap(QPixmap())
        self.top_view_label.setText(placeholder_text)
        self.front_view_label.setPixmap(QPixmap())
        self.front_view_label.setText(placeholder_text)
        self.side_view_label.setPixmap(QPixmap())
        self.side_view_label.setText(placeholder_text)
        self.original_pixmaps.clear()

    def clear_all_action(self, checked: bool = False) -> None:
        self._load_generation += 1
        if self.load_worker is not None:
            _safe_disconnect(self.load_worker.load_succeeded, self._on_load_succeeded)
            _safe_disconnect(self.load_worker.load_failed, self._on_load_failed)
            _safe_disconnect(self.load_worker.load_cancelled, self._on_load_cancelled)
            self._retire_worker(self.load_worker)
            self.load_worker = None
        self._close_load_progress()

        self.point_cloud_file = None
        self.loaded_point_cloud_data_for_3d = None
        self.generated_view_paths.clear()
        self.vlm_view_paths.clear()
        self.api_output_text.clear()
        self.raw_vlm_output_buffer = ""
        self.clear_views()
        self.load_button.setEnabled(True)
        self.analyze_button.setEnabled(False)
        if hasattr(self, "launch_3d_button"):
            self.launch_3d_button.setEnabled(False)
        self.statusBar().showMessage(self.i18n["status_ready"])

    def _disconnect_and_stop_worker(
        self, worker: QThread | None, timeout_ms: int = 3000
    ) -> None:
        if worker is None:
            return
        if isinstance(worker, ApiWorker):
            _safe_disconnect(worker.result_ready, self.append_api_result)
            _safe_disconnect(worker.error_occurred, self.handle_api_error)
            _safe_disconnect(worker.finished, self.on_api_finished)
        elif isinstance(worker, LoadRenderWorker):
            _safe_disconnect(worker.load_succeeded, self._on_load_succeeded)
            _safe_disconnect(worker.load_failed, self._on_load_failed)
            _safe_disconnect(worker.load_cancelled, self._on_load_cancelled)

        if worker.isRunning():
            worker.requestInterruption()
            worker.quit()
            if not worker.wait(timeout_ms):
                print(
                    f"Worker {type(worker).__name__} did not exit within {timeout_ms}ms, forcing termination."
                )
                worker.terminate()
                worker.wait(1000)

    def closeEvent(self, event) -> None:
        self.save_settings()
        self._load_generation += 1
        self._close_load_progress()

        active_workers: list[QThread] = []
        if self.api_worker is not None:
            active_workers.append(self.api_worker)
        if self.load_worker is not None:
            active_workers.append(self.load_worker)
        for retired in list(self._retired_workers):
            if retired not in active_workers:
                active_workers.append(retired)

        for worker in active_workers:
            self._disconnect_and_stop_worker(worker, timeout_ms=3000)

        self._retired_workers.clear()
        super().closeEvent(event)


if __name__ == "__main__":
    os.environ["OPEN3D_CPU_RENDERING"] = "false"

    app = QApplication(sys.argv)
    app.setApplicationName("PointCloudAnalyzer")
    app.setOrganizationName("MyCompany")

    QApplication.setStyle("Fusion")
    main_win = PointCloudAnalyzerApp()
    main_win.show()
    sys.exit(app.exec())
