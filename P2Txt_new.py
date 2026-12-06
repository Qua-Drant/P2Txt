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
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyleOptionButton,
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
    """在自定义 QSS 与 Fusion 风格下绘制清晰抗锯齿 V 形下拉箭头的组合框。"""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        arrow_color = self.palette().color(
            QPalette.ColorGroup.Normal
            if self.isEnabled()
            else QPalette.ColorGroup.Disabled,
            QPalette.ColorRole.ButtonText,
        )
        pen = QPen(arrow_color, 1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        cx = float(self.width()) - 12.0
        cy = float(self.height()) / 2.0
        chevron = QPainterPath()
        chevron.moveTo(QPointF(cx - 3.8, cy - 1.6))
        chevron.lineTo(QPointF(cx, cy + 2.2))
        chevron.lineTo(QPointF(cx + 3.8, cy - 1.6))
        painter.drawPath(chevron)
        painter.end()


class LinearCheckBox(QCheckBox):
    """在自定义 QSS 勾选态（#5E6AD2）上绘制清晰白色对勾的复选框。"""

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self.isChecked():
            return
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        ind_rect = self.style().subElementRect(
            QStyle.SubElement.SE_CheckBoxIndicator, opt, self
        )
        if not ind_rect.isValid():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor("#FFFFFF"), 1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        x0 = float(ind_rect.x())
        y0 = float(ind_rect.y())
        w = float(ind_rect.width())
        h = float(ind_rect.height())
        check_path = QPainterPath()
        check_path.moveTo(QPointF(x0 + w * 0.23, y0 + h * 0.53))
        check_path.lineTo(QPointF(x0 + w * 0.43, y0 + h * 0.73))
        check_path.lineTo(QPointF(x0 + w * 0.78, y0 + h * 0.30))
        painter.drawPath(check_path)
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


LINEAR_LIGHT = {
    "bg": "#F7F8FA",
    "bg_alt": "#FFFFFF",
    "card_bg": "#FFFFFF",
    "fg": "#181A1F",
    "fg_muted": "#6B7280",
    "accent": "#5E6AD2",
    "primary_hover": "#6875DF",
    "primary_pressed": "#4E5AC0",
    "primary_disabled_bg": "#C7CCF2",
    "primary_disabled_fg": "#FFFFFF",
    "button": "#FFFFFF",
    "button_hover": "#F1F3F7",
    "button_pressed": "#E6E9F0",
    "button_fg": "#181A1F",
    "border": "#E4E7EC",
    "border_hover": "#CBD1DC",
    "text_area_bg": "#FFFFFF",
    "input_bg": "#FFFFFF",
    "placeholder": "#9CA3AF",
    "tab_selected_bg": "#FFFFFF",
    "tab_selected_border": "#E4E7EC",
    "tab_hover_bg": "#ECEEF2",
    "disabled_bg": "#F3F4F6",
    "disabled_fg": "#9CA3AF",
    "disabled_border": "#E5E7EB",
    "checkbox_border": "#C4CAD4",
}
LINEAR_DARK = {
    "bg": "#0F1115",
    "bg_alt": "#161920",
    "card_bg": "#161920",
    "fg": "#ECEEF2",
    "fg_muted": "#8A8F98",
    "accent": "#5E6AD2",
    "primary_hover": "#6875DF",
    "primary_pressed": "#4E5AC0",
    "primary_disabled_bg": "#252A40",
    "primary_disabled_fg": "#6C7393",
    "button": "#1C2029",
    "button_hover": "#252A36",
    "button_pressed": "#171A22",
    "button_fg": "#ECEEF2",
    "border": "#262A34",
    "border_hover": "#383E4C",
    "text_area_bg": "#161920",
    "input_bg": "#161920",
    "placeholder": "#5C6270",
    "tab_selected_bg": "#222733",
    "tab_selected_border": "#323846",
    "tab_hover_bg": "#191D26",
    "disabled_bg": "#14171E",
    "disabled_fg": "#545B69",
    "disabled_border": "#20242D",
    "checkbox_border": "#3E4554",
}

# 保留历史常量别名以兼容外部导入
MORANDI_LIGHT = LINEAR_LIGHT
MORANDI_DARK = LINEAR_DARK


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
        self.setGeometry(100, 100, 1200, 720)
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(16, 12, 16, 12)
        main_layout.setSpacing(12)

        top_bar = QFrame()
        top_bar.setObjectName("topToolbar")
        top_controls_layout = QHBoxLayout(top_bar)
        top_controls_layout.setContentsMargins(12, 8, 12, 8)
        top_controls_layout.setSpacing(10)

        self.lang_label_widget = QLabel()
        self.lang_label_widget.setObjectName("mutedLabel")
        top_controls_layout.addWidget(self.lang_label_widget)

        self.lang_combo = ArrowComboBox()
        self.lang_combo.addItem("中文", "zh")
        self.lang_combo.addItem("English", "en")
        self.lang_combo.setMinimumWidth(98)
        current_idx = self.lang_combo.findData(self.current_lang)
        if current_idx != -1:
            self.lang_combo.setCurrentIndex(current_idx)
        cast(SignalLike, self.lang_combo.currentIndexChanged).connect(
            self.change_language
        )
        top_controls_layout.addWidget(self.lang_combo)

        top_divider = QFrame()
        top_divider.setObjectName("toolbarDivider")
        top_divider.setFrameShape(QFrame.Shape.VLine)
        top_divider.setFixedWidth(1)
        top_divider.setFixedHeight(18)
        top_controls_layout.addWidget(top_divider)

        self.api_key_label = QLabel()
        self.api_key_label.setObjectName("mutedLabel")
        top_controls_layout.addWidget(self.api_key_label)

        self.api_key_input = QLineEdit()
        if self.api_key_input_default:
            self.api_key_input.setText(self.api_key_input_default)
        self.api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_input.setMinimumWidth(250)
        self.api_key_input.setMaximumWidth(340)
        cast(SignalLike, self.api_key_input.textChanged).connect(
            lambda _text: self._refresh_api_key_placeholder()
        )
        top_controls_layout.addWidget(self.api_key_input)

        self.remember_key_checkbox = LinearCheckBox()
        self.remember_key_checkbox.setChecked(self.remember_api_key_default)
        cast(SignalLike, self.remember_key_checkbox.toggled).connect(
            self._on_remember_key_toggled
        )
        top_controls_layout.addWidget(self.remember_key_checkbox)

        top_controls_layout.addStretch(1)

        self.dark_mode_button = QPushButton()
        self.dark_mode_button.setObjectName("secondaryButton")
        cast(SignalLike, self.dark_mode_button.clicked).connect(
            self.toggle_dark_mode
        )
        top_controls_layout.addWidget(self.dark_mode_button)
        main_layout.addWidget(top_bar)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(8)

        left_pane = QWidget()
        left_layout = QVBoxLayout(left_pane)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(6)
        self.view_tabs = QTabWidget()
        self.view_tabs.tabBar().setDrawBase(False)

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
        threed_view_layout.setSpacing(14)

        self.threed_placeholder_label = QLabel(
            self.i18n.get(
                "threed_placeholder",
                "Load point cloud and click 'Launch 3D Viewer'",
            )
        )
        self.threed_placeholder_label.setObjectName("mutedLabel")
        self.threed_placeholder_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        threed_view_layout.addStretch(1)
        threed_view_layout.addWidget(self.threed_placeholder_label)

        self.launch_3d_button = QPushButton()
        self.launch_3d_button.setObjectName("secondaryButton")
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
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(6)
        self.output_label = QLabel()
        self.output_label.setObjectName("sectionTitle")
        self.output_label.setFixedHeight(31)
        right_layout.addWidget(self.output_label)
        self.api_output_text = QTextEdit()
        self.api_output_text.setObjectName("outputCard")
        self.api_output_text.setReadOnly(True)
        right_layout.addWidget(self.api_output_text)
        self.splitter.addWidget(right_pane)
        self.splitter.setSizes([610, 550])
        main_layout.addWidget(self.splitter, stretch=1)

        bottom_buttons_layout = QHBoxLayout()
        bottom_buttons_layout.setContentsMargins(0, 2, 0, 0)
        bottom_buttons_layout.setSpacing(10)

        self.load_button = QPushButton()
        self.load_button.setObjectName("secondaryButton")
        cast(SignalLike, self.load_button.clicked).connect(
            self.load_point_cloud_action
        )
        bottom_buttons_layout.addWidget(self.load_button)

        self.clear_button = QPushButton()
        self.clear_button.setObjectName("secondaryButton")
        cast(SignalLike, self.clear_button.clicked).connect(
            self.clear_all_action
        )
        bottom_buttons_layout.addWidget(self.clear_button)

        bottom_buttons_layout.addStretch(1)

        self.analyze_button = QPushButton()
        self.analyze_button.setObjectName("primaryActionButton")
        cast(SignalLike, self.analyze_button.clicked).connect(
            self.analyze_scene_action
        )
        self.analyze_button.setEnabled(False)
        bottom_buttons_layout.addWidget(self.analyze_button)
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
        fg_muted = self.current_theme["fg_muted"]
        bg_color = self.current_theme["bg"]
        card_bg = self.current_theme["card_bg"]
        text_area_bg_color = self.current_theme["text_area_bg"]
        input_bg = self.current_theme["input_bg"]
        button_color = self.current_theme["button"]
        button_hover = self.current_theme["button_hover"]
        button_pressed = self.current_theme["button_pressed"]
        button_fg_color = self.current_theme["button_fg"]
        border_color = self.current_theme["border"]
        border_hover = self.current_theme["border_hover"]
        accent_color = self.current_theme["accent"]
        primary_hover = self.current_theme["primary_hover"]
        primary_pressed = self.current_theme["primary_pressed"]
        primary_disabled_bg = self.current_theme["primary_disabled_bg"]
        primary_disabled_fg = self.current_theme["primary_disabled_fg"]
        tab_selected_bg = self.current_theme["tab_selected_bg"]
        tab_selected_border = self.current_theme["tab_selected_border"]
        tab_hover_bg = self.current_theme["tab_hover_bg"]
        disabled_bg_color = self.current_theme["disabled_bg"]
        disabled_fg_color = self.current_theme["disabled_fg"]
        disabled_border_color = self.current_theme["disabled_border"]
        checkbox_border_color = self.current_theme["checkbox_border"]
        highlighted_text_color_on_accent_str = "#FFFFFF"

        common_style = f"""
            QMainWindow {{
                background-color: {bg_color};
            }}
            QWidget {{
                color: {fg_color};
                font-family: "Inter", "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
                font-size: 13px;
            }}
            QFrame#topToolbar {{
                background-color: {card_bg};
                border: 1px solid {border_color};
                border-radius: 8px;
            }}
            QFrame#toolbarDivider {{
                background-color: {border_color};
                border: none;
            }}
            QLabel {{
                color: {fg_color};
                background-color: transparent;
            }}
            QLabel#mutedLabel {{
                color: {fg_muted};
                font-size: 12px;
                font-weight: 500;
            }}
            QLabel#sectionTitle {{
                color: {fg_muted};
                font-size: 12px;
                font-weight: 600;
                padding: 4px 2px;
            }}
            QCheckBox {{
                color: {fg_muted};
                background-color: transparent;
                spacing: 6px;
                padding: 3px 6px;
                font-size: 12px;
                font-weight: 500;
            }}
            QCheckBox:hover {{
                color: {fg_color};
            }}
            QCheckBox::indicator {{
                width: 16px;
                height: 16px;
                border: 1px solid {checkbox_border_color};
                border-radius: 4px;
                background-color: {input_bg};
            }}
            QCheckBox::indicator:hover {{
                border: 1px solid {accent_color};
            }}
            QCheckBox::indicator:checked {{
                background-color: {accent_color};
                border: 1px solid {accent_color};
            }}
            QPushButton {{
                background-color: {button_color};
                color: {button_fg_color};
                border: 1px solid {border_color};
                padding: 6px 14px;
                min-height: 20px;
                border-radius: 6px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {button_hover};
                border: 1px solid {border_hover};
            }}
            QPushButton:pressed {{
                background-color: {button_pressed};
            }}
            QPushButton:disabled {{
                background-color: {disabled_bg_color};
                color: {disabled_fg_color};
                border: 1px solid {disabled_border_color};
            }}
            QPushButton#primaryActionButton {{
                background-color: {accent_color};
                color: #FFFFFF;
                border: 1px solid {accent_color};
                padding: 6px 20px;
                min-height: 20px;
                border-radius: 6px;
                font-weight: 600;
            }}
            QPushButton#primaryActionButton:hover {{
                background-color: {primary_hover};
                border: 1px solid {primary_hover};
            }}
            QPushButton#primaryActionButton:pressed {{
                background-color: {primary_pressed};
                border: 1px solid {primary_pressed};
            }}
            QPushButton#primaryActionButton:disabled {{
                background-color: {primary_disabled_bg};
                color: {primary_disabled_fg};
                border: 1px solid {primary_disabled_bg};
            }}
            QLineEdit {{
                background-color: {input_bg};
                color: {fg_color};
                border: 1px solid {border_color};
                padding: 5px 10px;
                min-height: 20px;
                border-radius: 6px;
                selection-background-color: {accent_color};
                selection-color: {highlighted_text_color_on_accent_str};
            }}
            QLineEdit:hover {{
                border: 1px solid {border_hover};
            }}
            QLineEdit:focus {{
                border: 1px solid {accent_color};
            }}
            QTextEdit {{
                background-color: {text_area_bg_color};
                color: {fg_color};
                border: 1px solid {border_color};
                padding: 10px 12px;
                border-radius: 8px;
                selection-background-color: {accent_color};
                selection-color: {highlighted_text_color_on_accent_str};
            }}
            QTextEdit:focus {{
                border: 1px solid {accent_color};
            }}
            QTabWidget::pane {{
                border: 1px solid {border_color};
                background-color: {card_bg};
                border-radius: 8px;
                padding: 6px;
            }}
            QTabWidget::tab-bar {{
                left: 0px;
            }}
            QTabWidget > QWidget {{
                background-color: {card_bg};
            }}
            QTabWidget > QWidget > QLabel {{
                background-color: {card_bg};
                color: {fg_muted};
            }}
            QTabBar {{
                background-color: {bg_color};
                border: none;
            }}
            QTabBar::tab {{
                background-color: transparent;
                color: {fg_muted};
                border: 1px solid transparent;
                padding: 5px 14px;
                margin-right: 4px;
                margin-bottom: 6px;
                border-radius: 6px;
                font-size: 12px;
                font-weight: 500;
            }}
            QTabBar::tab:selected {{
                background-color: {tab_selected_bg};
                color: {fg_color};
                border: 1px solid {tab_selected_border};
                font-weight: 600;
            }}
            QTabBar::tab:!selected:hover {{
                background-color: {tab_hover_bg};
                color: {fg_color};
            }}
            QSplitter::handle {{
                background-color: {border_color};
            }}
            QSplitter::handle:horizontal {{
                width: 2px;
                margin: 36px 3px 4px 3px;
                background-color: {border_color};
            }}
            QSplitter::handle:horizontal:hover {{
                background-color: {accent_color};
            }}
            QSplitter::handle:vertical {{
                height: 2px;
                margin: 3px 0;
                background-color: {border_color};
            }}
            QSplitter::handle:vertical:hover {{
                background-color: {accent_color};
            }}
            QComboBox {{
                border: 1px solid {border_color};
                padding: 5px 28px 5px 10px;
                min-height: 20px;
                background-color: {button_color};
                color: {button_fg_color};
                border-radius: 6px;
                font-weight: 500;
                selection-background-color: {accent_color};
                selection-color: {highlighted_text_color_on_accent_str};
            }}
            QComboBox:hover {{
                background-color: {button_hover};
                border: 1px solid {border_hover};
            }}
            QComboBox:focus {{
                border: 1px solid {accent_color};
            }}
            QComboBox:editable {{
                background-color: {input_bg};
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 24px;
                border-left-width: 1px;
                border-left-color: {border_color};
                border-left-style: solid;
                border-top-right-radius: 6px;
                border-bottom-right-radius: 6px;
            }}
            QComboBox::down-arrow {{
                width: 0px;
                height: 0px;
                border: none;
            }}
            QComboBox QAbstractItemView {{
                border: 1px solid {border_color};
                background-color: {card_bg};
                color: {fg_color};
                padding: 4px;
                outline: none;
                selection-background-color: {accent_color};
                selection-color: {highlighted_text_color_on_accent_str};
            }}
            QStatusBar {{
                background-color: {bg_color};
                color: {fg_muted};
                border-top: 1px solid {border_color};
                font-size: 12px;
            }}
            QMessageBox, QProgressDialog {{
                background-color: {card_bg};
                color: {fg_color};
            }}
            QMessageBox QLabel, QProgressDialog QLabel {{
                color: {fg_color};
                background-color: transparent;
            }}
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
