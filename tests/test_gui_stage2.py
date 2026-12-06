import importlib.util
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

HAS_PYQT6 = importlib.util.find_spec("PyQt6") is not None

if HAS_PYQT6:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QCoreApplication, QSettings, QThread
    from PyQt6.QtWidgets import QApplication, QMessageBox

    import P2Txt_new
    import p2txt_core


def _ensure_qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
        QApplication.setStyle("Fusion")
    return app


def _pump_until(predicate, timeout_sec: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            QCoreApplication.processEvents()
            return True
        time.sleep(0.01)
    QCoreApplication.processEvents()
    return bool(predicate())


def _write_sample_pc(path: str, label: int = 1) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"1.0 2.0 3.0 0.8 {label}\n4.0 5.0 6.0 0.6 2\n")


@unittest.skipUnless(HAS_PYQT6, "PyQt6 not installed in headless environment")
class GuiStage2BaseTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _ensure_qapp()

    def setUp(self):
        super().setUp()
        self._tmp_obj = tempfile.TemporaryDirectory()
        self.tmp_dir = self._tmp_obj.name
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp_dir)

        self._saved_env_key = os.environ.pop("DASHSCOPE_API_KEY", None)
        # 严禁任何测试发起真实外网 socket 连接
        self._socket_patch = mock.patch.object(
            socket.socket,
            "connect",
            side_effect=AssertionError("测试期间严禁外网连接"),
        )
        self._socket_patch.start()

        # 严禁无参数回退触碰本机注册表 HKCU\Software\MyCompany\PointCloudAnalyzer
        self.ini_path = os.path.join(self.tmp_dir, "test_settings.ini")

    def tearDown(self):
        self._socket_patch.stop()
        if self._saved_env_key is None:
            os.environ.pop("DASHSCOPE_API_KEY", None)
        else:
            os.environ["DASHSCOPE_API_KEY"] = self._saved_env_key
        os.chdir(self._old_cwd)
        self._tmp_obj.cleanup()
        super().tearDown()

    def make_ini_settings(self) -> "QSettings":
        return QSettings(self.ini_path, QSettings.Format.IniFormat)


@unittest.skipUnless(HAS_PYQT6, "PyQt6 not installed in headless environment")
class KeyGovernanceTest(GuiStage2BaseTestCase):
    def test_default_unchecked_clears_legacy_plaintext_key_on_startup_and_save(self):
        seeded = self.make_ini_settings()
        seeded.setValue("api_key", "sk-legacy-plaintext")
        seeded.setValue("language", "en")
        seeded.sync()

        win = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        try:
            self.assertFalse(win.remember_key_checkbox.isChecked())
            self.assertEqual(win.api_key_input.text(), "")
            # 启动时未勾选记住密钥，旧明文 api_key 必须已被清除
            check_after_boot = self.make_ini_settings()
            self.assertIsNone(check_after_boot.value("api_key", None))

            # 输入临时会话密钥但不勾记住密钥，切换主题/语言/保存均不得落盘
            win.api_key_input.setText("sk-session-only")
            win.toggle_dark_mode()
            win.save_settings()
            check_after_save = self.make_ini_settings()
            self.assertIsNone(check_after_save.value("api_key", None))
        finally:
            win.close()

    def test_opt_in_remember_persists_and_unchecking_purges_immediately(self):
        win = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        try:
            win.api_key_input.setText("sk-remembered-123")
            win.remember_key_checkbox.setChecked(True)
            win.save_settings()
        finally:
            win.close()

        win2 = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        try:
            self.assertTrue(win2.remember_key_checkbox.isChecked())
            self.assertEqual(win2.api_key_input.text(), "sk-remembered-123")

            # 取消勾选后立即从配置清除明文密钥
            win2.remember_key_checkbox.setChecked(False)
            verify_ini = self.make_ini_settings()
            self.assertIsNone(verify_ini.value("api_key", None))
        finally:
            win2.close()

    def test_resolution_order_and_env_var_never_copied_into_input_or_ini(self):
        os.environ["DASHSCOPE_API_KEY"] = "sk-from-env"
        win = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        try:
            # 环境变量存在时输入框保持为空，仅在占位符提示，防误存进 QSettings
            self.assertEqual(win.api_key_input.text(), "")
            self.assertIn("DASHSCOPE_API_KEY", win.api_key_input.placeholderText())
            self.assertEqual(win.resolve_api_key(), "sk-from-env")

            # 即使勾选记住密钥并保存，空输入框也不得把环境变量写进 INI
            win.remember_key_checkbox.setChecked(True)
            win.save_settings()
            self.assertIsNone(self.make_ini_settings().value("api_key", None))

            # 1. 输入框非空优先于环境变量
            win.api_key_input.setText("sk-from-input")
            self.assertEqual(win.resolve_api_key(), "sk-from-input")

            # 3. 输入框为空且无环境变量时回退到已存配置
            win.save_settings()  # 此时已勾选且有输入，写入 sk-from-input
            win.api_key_input.setText("")
            os.environ.pop("DASHSCOPE_API_KEY", None)
            self.assertEqual(win.resolve_api_key(), "sk-from-input")
        finally:
            win.close()


@unittest.skipUnless(HAS_PYQT6, "PyQt6 not installed in headless environment")
class ApiWorkerAndS1Test(GuiStage2BaseTestCase):
    def _prepare_loaded_window(self):
        pc_file = os.path.join(self.tmp_dir, "scene.txt")
        _write_sample_pc(pc_file)
        win = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        worker = win.start_point_cloud_load(pc_file)
        self.assertTrue(_pump_until(lambda: not worker.isRunning() and bool(win.vlm_view_paths)))
        return win

    def _make_fake_dashscope_module(self, call_fn):
        fake_ds = types.ModuleType("dashscope")
        fake_ds.MultiModalConversation = types.SimpleNamespace(call=call_fn)
        fake_entities = types.ModuleType("dashscope.api_entities")
        fake_resp = types.ModuleType("dashscope.api_entities.dashscope_response")
        fake_resp.Role = types.SimpleNamespace(SYSTEM="system", USER="user")
        return {
            "dashscope": fake_ds,
            "dashscope.api_entities": fake_entities,
            "dashscope.api_entities.dashscope_response": fake_resp,
        }

    def _make_chunk(self, status_code=200, text="", code="", message="", request_id="req-1"):
        msg = types.SimpleNamespace(content=[{"text": text}] if text else [])
        choice = types.SimpleNamespace(message=msg)
        output = types.SimpleNamespace(choices=[choice])
        return types.SimpleNamespace(
            status_code=status_code,
            output=output,
            code=code,
            message=message,
            request_id=request_id,
        )

    def test_streaming_uses_vlm_1280_uris_and_emits_finished_exactly_once(self):
        win = self._prepare_loaded_window()
        captured_calls = []

        def fake_call(**kwargs):
            captured_calls.append(kwargs)
            yield self._make_chunk(200, text="# 场景结果\n第一行")
            yield self._make_chunk(200, text="\n第二行。")

        finished_counter = []
        os.environ["DASHSCOPE_API_KEY"] = "sk-env-mock"
        try:
            with mock.patch.dict(sys.modules, self._make_fake_dashscope_module(fake_call)):
                win.analyze_scene_action()
                self.assertIsNotNone(win.api_worker)
                win.api_worker.finished.connect(lambda: finished_counter.append(1))
                self.assertTrue(_pump_until(lambda: not win.api_worker.isRunning()))

            self.assertEqual(len(finished_counter), 1)
            self.assertEqual(len(captured_calls), 1)
            self.assertEqual(captured_calls[0]["api_key"], "sk-env-mock")

            user_content = captured_calls[0]["messages"][1]["content"]
            image_uris = [item["image"] for item in user_content if "image" in item]
            self.assertEqual(len(image_uris), 3)
            for uri, expected_name in zip(
                image_uris, ("front_vlm.png", "side_vlm.png", "top_vlm.png")
            ):
                self.assertTrue(uri.startswith("file:///"))
                self.assertTrue(uri.endswith("/" + expected_name))

            self.assertIn("第一行 第二行。", win.api_output_text.toPlainText())
            self.assertEqual(
                win.statusBar().currentMessage(),
                win.i18n["status_analysis_complete"],
            )
        finally:
            win.close()

    def test_error_flag_prevents_on_api_finished_overwrite_and_emits_once(self):
        win = self._prepare_loaded_window()

        def fake_error_call(**_kwargs):
            # S6：先产出一帧 200 正常流式文本，使 raw_vlm_output_buffer 非空，再返回错误帧
            yield self._make_chunk(
                status_code=200,
                text="已接收的半截流式分析\n- 建筑物位于北侧",
            )
            yield self._make_chunk(
                status_code=500,
                code="InternalError",
                message="Upstream service error.",
            )

        finished_counter = []
        win.api_key_input.setText("sk-bad")
        try:
            with (
                mock.patch.dict(sys.modules, self._make_fake_dashscope_module(fake_error_call)),
                mock.patch.object(QMessageBox, "critical") as mock_crit,
                mock.patch.object(win, "save_settings", wraps=win.save_settings) as spy_save,
            ):
                win.analyze_scene_action()
                win.api_worker.finished.connect(lambda: finished_counter.append(1))
                self.assertTrue(_pump_until(lambda: not win.api_worker.isRunning()))

            self.assertEqual(len(finished_counter), 1)
            mock_crit.assert_called_once()
            self.assertTrue(win._api_had_error)
            self.assertIn("已接收的半截流式分析", win.api_output_text.toPlainText())
            self.assertEqual(spy_save.call_count, 0)
            self.assertEqual(
                win.statusBar().currentMessage(),
                win.i18n["status_ready"],
            )
            self.assertNotEqual(
                win.statusBar().currentMessage(),
                win.i18n["status_analysis_complete"],
            )
            self.assertTrue(win.load_button.isEnabled())
            self.assertTrue(win.analyze_button.isEnabled())
        finally:
            win.close()

    def test_api_worker_cooperative_interruption_stops_stream(self):
        win = self._prepare_loaded_window()
        worker_ref = {}
        chunks_emitted = []

        def fake_interruptible_call(**_kwargs):
            yield self._make_chunk(200, text="首段")
            worker_ref["w"].requestInterruption()
            chunks_emitted.append("after_interrupt")
            yield self._make_chunk(200, text="不应送达的第二段")

        errors = []
        worker = P2Txt_new.ApiWorker(
            "sk-mock",
            win.vlm_view_paths,
            "sys",
            "user",
        )
        worker_ref["w"] = worker
        received = []
        worker.result_ready.connect(received.append)
        worker.error_occurred.connect(errors.append)
        try:
            with mock.patch.dict(
                sys.modules, self._make_fake_dashscope_module(fake_interruptible_call)
            ):
                worker.start()
                self.assertTrue(_pump_until(lambda: not worker.isRunning()))
            self.assertEqual(errors, [])
            self.assertEqual(received, ["首段"])
            self.assertTrue(worker.was_interrupted)
        finally:
            win.close()


@unittest.skipUnless(HAS_PYQT6, "PyQt6 not installed in headless environment")
class LoadRenderWorkerAndLifecycleTest(GuiStage2BaseTestCase):
    def test_single_read_count_and_clear_all_purges_thumbnails(self):
        pc_path = os.path.join(self.tmp_dir, "single_read.txt")
        _write_sample_pc(pc_path)

        win = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        try:
            with (
                mock.patch(
                    "P2Txt_new.load_point_cloud",
                    wraps=p2txt_core.load_point_cloud,
                ) as spy_load,
                mock.patch("numpy.loadtxt", wraps=np.loadtxt) as spy_loadtxt,
            ):
                worker = win.start_point_cloud_load(pc_path)
                self.assertTrue(_pump_until(lambda: not worker.isRunning() and win.load_button.isEnabled()))

                # 严格验证整个加载+渲染链路只读取点云文件 1 次
                self.assertEqual(spy_load.call_count, 1)
                self.assertEqual(spy_loadtxt.call_count, 1)

            self.assertEqual(len(win.generated_view_paths), 6)
            self.assertEqual(set(win.vlm_view_paths.keys()), {"top", "front", "side"})
            self.assertEqual(len(win.original_pixmaps), 3)
            self.assertTrue(win.analyze_button.isEnabled())

            # clear_all_action 同步清理缩略图与原图引用
            win.clear_all_action()
            self.assertEqual(win.generated_view_paths, {})
            self.assertEqual(win.vlm_view_paths, {})
            self.assertEqual(win.original_pixmaps, {})
            self.assertFalse(win.analyze_button.isEnabled())
            self.assertFalse(win.launch_3d_button.isEnabled())
        finally:
            win.close()

    def test_progress_cancel_requests_interruption_and_discards_result(self):
        pc_path = os.path.join(self.tmp_dir, "slow_cancel.txt")
        _write_sample_pc(pc_path)

        entered_render = threading.Event()
        allow_continue = threading.Event()
        orig_render = p2txt_core.render_loaded_point_cloud_views

        def slow_render(*args, **kwargs):
            entered_render.set()
            allow_continue.wait(timeout=3.0)
            return orig_render(*args, **kwargs)

        win = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        try:
            with mock.patch(
                "P2Txt_new.render_loaded_point_cloud_views",
                side_effect=slow_render,
            ):
                worker = win.start_point_cloud_load(pc_path)
                self.assertTrue(entered_render.wait(timeout=3.0))
                self.assertIsNotNone(win._load_progress_dialog)
                # 触发进度框“取消”信号，线程运行期间 Qt 中断标志为 True
                win._load_progress_dialog.canceled.emit()
                self.assertTrue(worker.isInterruptionRequested())
                allow_continue.set()
                self.assertTrue(_pump_until(lambda: not worker.isRunning()))

            self.assertTrue(worker.was_cancelled)
            self.assertIsNone(win.point_cloud_file)
            self.assertEqual(win.generated_view_paths, {})
            self.assertEqual(win.vlm_view_paths, {})
            self.assertTrue(win.load_button.isEnabled())
        finally:
            win.close()

    def test_generation_token_blocks_stale_worker_crosstalk(self):
        file_a = os.path.join(self.tmp_dir, "scene_a.txt")
        file_b = os.path.join(self.tmp_dir, "scene_b.txt")
        _write_sample_pc(file_a, label=1)
        _write_sample_pc(file_b, label=4)

        hold_a = threading.Event()
        started_a = threading.Event()
        orig_load = p2txt_core.load_point_cloud

        def controlled_load(fpath):
            res = orig_load(fpath)
            if fpath == file_a:
                started_a.set()
                hold_a.wait(timeout=3.0)
            return res

        win = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        try:
            with mock.patch("P2Txt_new.load_point_cloud", side_effect=controlled_load):
                worker_a = win.start_point_cloud_load(file_a)
                self.assertTrue(started_a.wait(timeout=3.0))
                gen_a = worker_a.generation

                # 在 A 尚未结束时立即启动 B（代数递增）
                worker_b = win.start_point_cloud_load(file_b)
                hold_a.set()
                self.assertTrue(
                    _pump_until(
                        lambda: not worker_a.isRunning()
                        and not worker_b.isRunning()
                        and win.point_cloud_file == file_b
                    )
                )

            # 即使手动向槽注入旧代数 gen_a 的晚到成功信号，也必须被彻底拦截
            win._on_load_succeeded(
                gen_a,
                file_a,
                np.zeros((1, 3)),
                np.array([1]),
                {"top": "stale.png"},
            )
            self.assertEqual(win.point_cloud_file, file_b)
            self.assertNotEqual(win.generated_view_paths.get("top"), "stale.png")
        finally:
            win.close()

    def test_close_event_disconnects_slots_and_stops_both_workers(self):
        pc_path = os.path.join(self.tmp_dir, "closing.txt")
        _write_sample_pc(pc_path)

        in_load = threading.Event()
        in_api = threading.Event()

        def blocking_load(_fpath):
            in_load.set()
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                worker = QThread.currentThread()
                if worker is not None and worker.isInterruptionRequested():
                    break
                time.sleep(0.02)
            return (
                np.array([1.0]),
                np.array([2.0]),
                np.array([3.0]),
                np.array([1]),
                np.array([0.5]),
                np.array([[1.0, 2.0, 3.0]]),
            )

        win = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        # 先准备一个运行中的假 ApiWorker 和运行中的 LoadRenderWorker
        dummy_img = os.path.join(self.tmp_dir, "front_vlm.png")
        with open(dummy_img, "wb") as f:
            f.write(b"x")

        def blocking_api_call(**_kwargs):
            in_api.set()
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                worker = QThread.currentThread()
                if worker is not None and worker.isInterruptionRequested():
                    return
                time.sleep(0.02)
            yield types.SimpleNamespace(status_code=200, output=None)

        fake_ds = types.ModuleType("dashscope")
        fake_ds.MultiModalConversation = types.SimpleNamespace(call=blocking_api_call)
        fake_entities = types.ModuleType("dashscope.api_entities")
        fake_resp = types.ModuleType("dashscope.api_entities.dashscope_response")
        fake_resp.Role = types.SimpleNamespace(SYSTEM="system", USER="user")

        with (
            mock.patch("P2Txt_new.load_point_cloud", side_effect=blocking_load),
            mock.patch.dict(
                sys.modules,
                {
                    "dashscope": fake_ds,
                    "dashscope.api_entities": fake_entities,
                    "dashscope.api_entities.dashscope_response": fake_resp,
                },
            ),
        ):
            load_w = win.start_point_cloud_load(pc_path)
            api_w = P2Txt_new.ApiWorker(
                "sk-mock",
                {"front": dummy_img, "side": dummy_img, "top": dummy_img},
                "sys",
                "usr",
            )
            api_w.result_ready.connect(win.append_api_result)
            api_w.error_occurred.connect(win.handle_api_error)
            api_w.finished.connect(win.on_api_finished)
            win.api_worker = api_w
            api_w.start()

            self.assertTrue(in_load.wait(timeout=3.0))
            self.assertTrue(in_api.wait(timeout=3.0))

            win.close()
            self.assertFalse(load_w.isRunning())
            self.assertFalse(api_w.isRunning())


@unittest.skipUnless(HAS_PYQT6, "PyQt6 not installed in headless environment")
class QssFilterAndIconContractTest(GuiStage2BaseTestCase):
    def test_qss_has_all_semicolons_and_horizontal_splitter_uses_width(self):
        win = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        try:
            qss = win.styleSheet()
            self.assertIn(";", qss)
            blocks = re.findall(r"\{([^{}]*)\}", qss)
            self.assertGreater(len(blocks), 15)
            for block in blocks:
                stripped = re.sub(r"/\*.*?\*/", "", block, flags=re.S).strip()
                if stripped:
                    self.assertTrue(
                        stripped.endswith(";"),
                        f"QSS 块末尾缺少分号: {stripped!r}",
                    )
                    parts = [p.strip() for p in stripped.split(";") if p.strip()]
                    for decl in parts:
                        self.assertIn(":", decl, f"非法 QSS 声明: {decl!r}")

            horiz_match = re.search(
                r"QSplitter::handle:horizontal\s*\{([^}]*)\}", qss
            )
            self.assertIsNotNone(horiz_match)
            self.assertIn("width: 2px;", horiz_match.group(1))
            self.assertNotIn("height:", horiz_match.group(1))

            # 验证 Linear 风格核心设计令牌与主行动按钮层级
            self.assertEqual(P2Txt_new.LINEAR_DARK["bg"], "#0F1115")
            self.assertEqual(P2Txt_new.LINEAR_LIGHT["bg"], "#F7F8FA")
            self.assertEqual(P2Txt_new.LINEAR_DARK["accent"], "#5E6AD2")
            self.assertEqual(win.analyze_button.objectName(), "primaryActionButton")
            self.assertIn("QPushButton#primaryActionButton", qss)
            self.assertIn("#5E6AD2", qss)

            # 验证 LinearCheckBox 勾选态渲染出清晰亮色对勾像素
            win.remember_key_checkbox.resize(110, 26)
            win.remember_key_checkbox.setChecked(True)
            img = win.remember_key_checkbox.grab().toImage()
            bright_pixels = 0
            for x in range(min(26, img.width())):
                for y in range(img.height()):
                    c = img.pixelColor(x, y)
                    if c.red() > 235 and c.green() > 235 and c.blue() > 235:
                        bright_pixels += 1
            self.assertGreater(bright_pixels, 5)
            win.remember_key_checkbox.setChecked(False)
        finally:
            win.close()

    def test_file_dialog_filter_and_icon_loaded_outside_repo_cwd(self):
        # 当前 setUp 已将 cwd 切至临时目录，验证 ico.png 仍通过 Path(__file__) 正常加载
        win = P2Txt_new.PointCloudAnalyzerApp(settings=self.make_ini_settings())
        try:
            self.assertFalse(win.windowIcon().isNull())
            with mock.patch.object(
                P2Txt_new.QFileDialog,
                "getOpenFileName",
                return_value=("", ""),
            ) as mock_dlg:
                win.load_point_cloud_action()
                mock_dlg.assert_called_once()
                filter_arg = mock_dlg.call_args[0][3]
                self.assertEqual(filter_arg, "Text Files (*.txt);;All Files (*)")
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
