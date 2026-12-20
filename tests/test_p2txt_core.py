import ast
import os
import re
import tempfile
import unittest

import matplotlib as mpl
import numpy as np
from PIL import Image

import label_process
import p2txt_core

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_text(path: str, content: str, encoding: str = "utf-8") -> None:
    with open(path, "w", encoding=encoding) as handle:
        handle.write(content)


class CoreIsolationAndFontTest(unittest.TestCase):
    def test_p2txt_core_has_no_gui_or_pyplot_imports(self):
        core_path = os.path.join(REPO_ROOT, "p2txt_core.py")
        with open(core_path, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=core_path)

        forbidden_prefixes = (
            "PyQt6",
            "open3d",
            "dashscope",
            "pylab",
            "matplotlib.pyplot",
        )
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)

        for mod_name in imported:
            for bad in forbidden_prefixes:
                self.assertFalse(
                    mod_name == bad or mod_name.startswith(bad + "."),
                    f"p2txt_core.py 不应导入 {mod_name}",
                )

    def test_main_script_drops_pylab_and_pyplot(self):
        app_path = os.path.join(REPO_ROOT, "P2Txt_new.py")
        with open(app_path, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=app_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, ("pylab", "matplotlib.pyplot"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module, ("pylab", "matplotlib.pyplot"))

    def test_font_fallback_and_unicode_minus_configured(self):
        p2txt_core.configure_matplotlib_fonts()
        fonts = list(mpl.rcParams["font.sans-serif"])
        for expected in (
            "Microsoft YaHei",
            "SimHei",
            "PingFang SC",
            "Noto Sans CJK SC",
            "WenQuanYi Micro Hei",
            "DejaVu Sans",
        ):
            self.assertIn(expected, fonts)
        self.assertFalse(mpl.rcParams["axes.unicode_minus"])


class LoadPointCloudTest(unittest.TestCase):
    def test_loads_standard_and_float_integer_labels_from_label_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_6col = os.path.join(tmp, "raw6.txt")
            merged_5col = os.path.join(tmp, "merged5.txt")
            np.savetxt(
                raw_6col,
                [
                    [1.25, -2.5, 3.75, 0.8, 0.0, 4.0],
                    [4.0, 5.0, 6.0, 0.5, 2.0, np.nan],
                ],
            )
            label_process.process_file(raw_6col, merged_5col)

            x, y, z, labels, intensity, points = p2txt_core.load_point_cloud(merged_5col)
            self.assertEqual(points.shape, (2, 3))
            np.testing.assert_allclose(x, [1.25, 4.0])
            np.testing.assert_allclose(y, [-2.5, 5.0])
            np.testing.assert_allclose(z, [3.75, 6.0])
            np.testing.assert_allclose(intensity, [0.8, 0.5])
            self.assertTrue(np.issubdtype(labels.dtype, np.integer))
            np.testing.assert_array_equal(labels, [4, 2])

    def test_single_point_and_utf8_bom_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            single_path = os.path.join(tmp, "single_bom.txt")
            _write_text(single_path, "1.0 2.0 3.0 0.9 5.00000000\n", encoding="utf-8-sig")
            _, _, _, labels, _, points = p2txt_core.load_point_cloud(single_path)
            self.assertEqual(points.shape, (1, 3))
            np.testing.assert_array_equal(labels, [5])

    def test_empty_or_comment_only_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_path = os.path.join(tmp, "empty.txt")
            comment_path = os.path.join(tmp, "comments.txt")
            _write_text(empty_path, "")
            _write_text(comment_path, "# header\n   \n# footer\n")

            for p in (empty_path, comment_path):
                with self.assertRaises(ValueError):
                    p2txt_core.load_point_cloud(p)

    def test_reports_1_based_line_number_for_bad_token_columns_nan_inf_and_float_label(self):
        cases = [
            (
                "bad_token",
                "# 注释第1行\n\n1 2 3 0.5 1\n1 abc 3 0.5 2\n",
                "第 4 行",
            ),
            (
                "ragged_cols",
                "# comment\n1 2 3 0.5 1\n1 2 3 0.5\n",
                "第 3 行",
            ),
            (
                "uniform_4cols",
                "# comment\n1 2 3 0.5\n4 5 6 0.7\n",
                "第 2 行",
            ),
            (
                "nan_value",
                "1 2 3 0.5 1\n\n# skip\n4 5 6 0.5 2\n7 nan 9 0.5 1\n",
                "第 5 行",
            ),
            (
                "inf_value",
                "1 2 3 0.5 1\n4 5 -inf 0.5 2\n",
                "第 2 行",
            ),
            (
                "fractional_label",
                "# header\n1 2 3 0.5 1\n4 5 6 0.5 2\n7 8 9 0.5 2.5\n",
                "第 4 行",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, content, expected_line in cases:
                with self.subTest(case=name):
                    fpath = os.path.join(tmp, f"{name}.txt")
                    _write_text(fpath, content)
                    with self.assertRaises(ValueError) as ctx:
                        p2txt_core.load_point_cloud(fpath)
                    self.assertIn(expected_line, str(ctx.exception))


class LabelsToRgbTest(unittest.TestCase):
    def test_vectorized_mapping_and_unknown_fallback(self):
        empty_rgb = p2txt_core.labels_to_rgb([])
        self.assertEqual(empty_rgb.shape, (0, 3))

        labels = np.array([0, 1, 2, 3, 4, 5, 99, -3])
        colors = p2txt_core.labels_to_rgb(labels)
        self.assertEqual(colors.shape, (8, 3))
        default_rgb = p2txt_core.hex_to_rgb_float("#A9A9A9")
        np.testing.assert_allclose(colors[0], default_rgb)
        np.testing.assert_allclose(colors[1], (1.0, 0.0, 0.0))
        np.testing.assert_allclose(colors[3], (0.0, 0.0, 1.0))
        np.testing.assert_allclose(colors[6], default_rgb)
        np.testing.assert_allclose(colors[7], default_rgb)

    def test_large_array_vectorized(self):
        rng = np.random.default_rng(0)
        labels = rng.integers(-1, 8, size=600_000)
        colors = p2txt_core.labels_to_rgb(labels)
        self.assertEqual(colors.shape, (600_000, 3))
        self.assertEqual(colors.dtype, np.float64)


class RenderAndVlmImageTest(unittest.TestCase):
    def test_fixed_seed_2d_downsampling_above_500k(self):
        exact_500k = p2txt_core.sample_2d_indices(500_000)
        self.assertEqual(exact_500k.shape, (500_000,))
        self.assertEqual(int(exact_500k[0]), 0)
        self.assertEqual(int(exact_500k[-1]), 499_999)

        idx_a = p2txt_core.sample_2d_indices(600_000)
        idx_b = p2txt_core.sample_2d_indices(600_000)
        idx_c = p2txt_core.sample_2d_indices(600_000, seed=99)
        self.assertEqual(idx_a.shape, (500_000,))
        self.assertEqual(np.unique(idx_a).size, 500_000)
        np.testing.assert_array_equal(idx_a, idx_b)
        self.assertFalse(np.array_equal(idx_a, idx_c))

    def test_renders_zh_and_en_views_plus_ascii_1280px_vlm_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            pc_path = os.path.join(tmp, "sample.txt")
            _write_text(
                pc_path,
                "-1.0 -2.0 0.5 0.8 1\n"
                "0.0 1.5 2.0 0.6 2\n"
                "2.5 -0.5 1.0 0.9 4.00000000\n",
            )

            for lang in ("zh", "en"):
                with self.subTest(lang=lang):
                    out_dir = os.path.join(tmp, f"out_{lang}")
                    paths = p2txt_core.render_point_cloud_views(
                        pc_path, out_dir, p2txt_core.I18N_TEXTS[lang]
                    )
                    for key in ("top", "front", "side"):
                        self.assertIn(key, paths)
                        self.assertTrue(os.path.isfile(paths[key]))
                        with Image.open(paths[key]) as full_img:
                            self.assertEqual(full_img.size, (3000, 2400))

                        vlm_key = f"{key}_vlm"
                        self.assertIn(vlm_key, paths)
                        vlm_path = paths[vlm_key]
                        self.assertTrue(os.path.isfile(vlm_path))
                        vlm_name = os.path.basename(vlm_path)
                        self.assertTrue(vlm_name.isascii())
                        self.assertEqual(vlm_name, f"{key}_vlm.png")
                        with Image.open(vlm_path) as vlm_img:
                            self.assertLessEqual(max(vlm_img.size), 1280)
                            self.assertEqual(max(vlm_img.size), 1280)

                    vlm_map = p2txt_core.get_vlm_image_paths(paths)
                    self.assertEqual(
                        sorted(os.path.basename(p) for p in vlm_map.values()),
                        ["front_vlm.png", "side_vlm.png", "top_vlm.png"],
                    )

    def test_render_view_over_500k_points_succeeds_deterministically(self):
        rng = np.random.default_rng(7)
        n = 510_000
        x = rng.uniform(-10.0, 10.0, size=n)
        y = rng.uniform(-10.0, 10.0, size=n)
        labels = rng.integers(0, 6, size=n)

        with tempfile.TemporaryDirectory() as tmp:
            dir_a = os.path.join(tmp, "a")
            dir_b = os.path.join(tmp, "b")
            path_a = p2txt_core.render_view(
                x, y, labels, "Top", dir_a, p2txt_core.I18N_TEXTS["en"]
            )
            path_b = p2txt_core.render_view(
                x, y, labels, "Top", dir_b, p2txt_core.I18N_TEXTS["en"]
            )
            with open(path_a, "rb") as fa, open(path_b, "rb") as fb:
                self.assertEqual(fa.read(), fb.read())

    def test_unknown_labels_fallback_to_other_consistently_with_3d(self):
        with tempfile.TemporaryDirectory() as tmp:
            x = np.array([0.0, 1.0, 2.0])
            y = np.array([0.0, 1.0, 2.0])
            # 标签 6、7 不在 LABEL_COLORS 中，应统一归入 0 (Other) 绘制，与只有标签 0 的输出一致
            unknown_dir = os.path.join(tmp, "unknown")
            other_dir = os.path.join(tmp, "other")
            p_unknown = p2txt_core.render_view(
                x, y, np.array([6, 7, 99]), "Top", unknown_dir, p2txt_core.I18N_TEXTS["en"]
            )
            p_other = p2txt_core.render_view(
                x, y, np.array([0, 0, 0]), "Top", other_dir, p2txt_core.I18N_TEXTS["en"]
            )
            with open(p_unknown, "rb") as fu, open(p_other, "rb") as fo:
                self.assertEqual(fu.read(), fo.read())

    def test_explicit_pillow_listed_in_both_requirements_files(self):
        for fname in ("requirements.txt", "requirements-dev.txt"):
            req_path = os.path.join(REPO_ROOT, fname)
            with open(req_path, "r", encoding="utf-8") as handle:
                text = handle.read()
            self.assertRegex(text, r"(?im)^pillow\s*>=")


class ConsolidateVlmOutputTest(unittest.TestCase):
    def test_merges_soft_breaks_and_keeps_lists_and_headings(self):
        self.assertEqual(p2txt_core.consolidate_vlm_output(""), "")
        self.assertEqual(p2txt_core.consolidate_vlm_output("   \n  "), "")

        raw = (
            "# 场景概览\n"
            "第一句被流式断开\n"
            "第二句继续。\n\n\n\n"
            "- 建筑位于北侧\n"
            "- 树木位于南侧\n"
            "1. 道路贯穿东西\n"
        )
        cleaned = p2txt_core.consolidate_vlm_output(raw)
        self.assertIn("第一句被流式断开 第二句继续。", cleaned)
        self.assertIn("\n\n- 建筑位于北侧\n- 树木位于南侧\n1. 道路贯穿东西", cleaned)
        self.assertNotIn("\n\n\n", cleaned)


class I18nSymmetryAndTitleTest(unittest.TestCase):
    def test_en_and_zh_keys_and_placeholders_are_symmetric(self):
        en_dict = p2txt_core.I18N_TEXTS["en"]
        zh_dict = p2txt_core.I18N_TEXTS["zh"]
        self.assertEqual(set(en_dict.keys()), set(zh_dict.keys()))

        required_five = (
            "cancel_button",
            "progress_title",
            "error_processing_file",
            "error_no_2d_views_for_vlm",
            "error_no_images_loaded",
        )
        for key in required_five:
            self.assertIn(key, en_dict)
            self.assertIn(key, zh_dict)
            self.assertTrue(en_dict[key].strip())
            self.assertTrue(zh_dict[key].strip())

        placeholder_re = re.compile(r"\{([a-zA-Z0-9_]+)\}")
        for key in en_dict:
            self.assertIsInstance(en_dict[key], str)
            self.assertIsInstance(zh_dict[key], str)
            self.assertEqual(
                set(placeholder_re.findall(en_dict[key])),
                set(placeholder_re.findall(zh_dict[key])),
                f"语言键 {key!r} 的格式化占位符不一致",
            )

    def test_all_i18n_keys_referenced_in_main_gui_exist(self):
        app_path = os.path.join(REPO_ROOT, "P2Txt_new.py")
        with open(app_path, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=app_path)

        referenced_keys = set()
        for node in ast.walk(tree):
            # 匹配 *.i18n["key"] 或 i18n_texts["key"]
            if isinstance(node, ast.Subscript):
                target = node.value
                is_i18n = (
                    isinstance(target, ast.Attribute) and target.attr == "i18n"
                ) or (
                    isinstance(target, ast.Name) and target.id == "i18n_texts"
                )
                if is_i18n and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    referenced_keys.add(node.slice.value)
            # 匹配 *.i18n.get("key", ...)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "get" and node.args:
                    owner = node.func.value
                    is_i18n = (
                        isinstance(owner, ast.Attribute) and owner.attr == "i18n"
                    ) or (
                        isinstance(owner, ast.Name) and owner.id == "i18n_texts"
                    )
                    first_arg = node.args[0]
                    if is_i18n and isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                        referenced_keys.add(first_arg.value)

        self.assertGreater(len(referenced_keys), 20)
        missing_en = referenced_keys - set(p2txt_core.I18N_TEXTS["en"].keys())
        missing_zh = referenced_keys - set(p2txt_core.I18N_TEXTS["zh"].keys())
        self.assertEqual(missing_en, set())
        self.assertEqual(missing_zh, set())

    def test_chinese_view_title_has_no_duplicate_suffix(self):
        zh = p2txt_core.I18N_TEXTS["zh"]
        en = p2txt_core.I18N_TEXTS["en"]
        self.assertEqual(
            p2txt_core.format_view_title(zh["top_view_name"], zh["view_title_suffix"]),
            "俯视图",
        )
        self.assertEqual(
            p2txt_core.format_view_title(en["top_view_name"], en["view_title_suffix"]),
            "Top View",
        )
        self.assertEqual(p2txt_core.format_view_title("俯视图", "视图"), "俯视图")
        self.assertEqual(en["clear_button"], "Clear Output && Views")


class SampleAndDocsTest(unittest.TestCase):
    def test_bundled_sample_point_cloud_loads_with_all_six_labels_and_negatives(self):
        sample_path = os.path.join(REPO_ROOT, "examples", "scene_1.txt")
        self.assertTrue(os.path.isfile(sample_path))
        _, _, _, labels, _, points = p2txt_core.load_point_cloud(sample_path)
        self.assertGreaterEqual(points.shape[0], 400)
        self.assertLessEqual(points.shape[0], 600)
        self.assertEqual(set(np.unique(labels).tolist()), {0, 1, 2, 3, 4, 5})
        self.assertTrue(bool((points < 0).any()))

    def test_docs_images_budget_license_and_readme_relative_links(self):
        self.assertFalse(os.path.exists(os.path.join(REPO_ROOT, "REFACTOR_REPORT.md")))

        license_path = os.path.join(REPO_ROOT, "LICENSE")
        self.assertTrue(os.path.isfile(license_path))
        with open(license_path, "r", encoding="utf-8") as handle:
            lic_text = handle.read()
        self.assertIn("MIT + NO CLAUDE License (MITNC-1.0)", lic_text)
        self.assertIn("SPDX-License-Identifier: LicenseRef-MITNC-1.0", lic_text)
        self.assertIn("Copyright (c) 2025-2026 Qua-Drant", lic_text)

        images_dir = os.path.join(REPO_ROOT, "docs", "images")
        self.assertTrue(os.path.isdir(images_dir))
        png_files = [
            os.path.join(images_dir, name)
            for name in os.listdir(images_dir)
            if name.lower().endswith(".png")
        ]
        self.assertGreaterEqual(len(png_files), 2)
        total_bytes = sum(os.path.getsize(p) for p in png_files)
        self.assertLess(total_bytes, 450 * 1024)

        link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
        for doc_name in ("README.md", "README.en.md"):
            doc_path = os.path.join(REPO_ROOT, doc_name)
            self.assertTrue(os.path.isfile(doc_path))
            with open(doc_path, "r", encoding="utf-8") as handle:
                md_text = handle.read()
            self.assertNotIn("your-username", md_text)
            self.assertNotIn("P2Txt_new.spec", md_text)
            for raw_target in link_re.findall(md_text):
                target = raw_target.strip().split("#", 1)[0]
                if not target or target.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = os.path.normpath(os.path.join(REPO_ROOT, target))
                self.assertTrue(
                    os.path.exists(resolved),
                    f"{doc_name} 中存在断链: {raw_target!r}",
                )


if __name__ == "__main__":
    unittest.main()
