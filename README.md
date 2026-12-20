# P2Txt — 点云场景三维可视化与多模态智能分析桌面工具

[![CI](https://github.com/Qua-Drant/P2Txt/actions/workflows/ci.yml/badge.svg)](https://github.com/Qua-Drant/P2Txt/actions/workflows/ci.yml)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-5E6AD2.svg)](LICENSE)
![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB.svg)

简体中文 | [English](README.en.md)

**P2Txt** 是一款基于 **PyQt6**、**Open3D** 与 **阿里云百炼通义千问视觉大模型（`qwen-vl-max`）** 构建的点云场景可视化与多模态语义分析桌面工具。支持加载 5 列 `.txt` 点云数据，后台单次读取自动渲染三正交二维投影视图（俯视图 / 正视图 / 侧视图），一键唤起交互式三维点云查看器，并通过流式多模态推理输出结构化场景理解报告。

![P2Txt 中文深色主界面](docs/images/ui_zh_dark.png)

<details>
<summary>展开查看英文浅色模式与三正交投影视图示例</summary>

![P2Txt English Light Mode](docs/images/ui_en_light.png)

![Synthetic Scene Orthogonal Projections](docs/images/views_triptych.png)

</details>

---

## 核心特性

- **现代 Linear 风格深浅色双主题 UI**：内置黑曜石深色（`#0F1115`）与冷白石板灰浅色（`#F7F8FA`）双主题及中英双语实时切换，主次操作层级清晰。
- **无头渲染核心与大点云抽稀**：核心模块 `p2txt_core.py` 全程采用线程安全的面向对象 `Figure + FigureCanvasAgg` 渲染；点数超过 50 万时自动按固定随机种子做确定性二维抽稀，保障交互流畅。
- **交互式三维点云渲染**：集成 Open3D 查看器，采用纯 NumPy 向量化标签配色映射，支持二维与三维未知标签一致回退为 `Other`。
- **多模态 VLM 流式场景分析**：自动生成长边 `<=1280px`、纯 ASCII 文件名的 `*_vlm.png` 缩略图喂入 `qwen-vl-max`，节省图像 Token 消耗并实时流式渲染 Markdown 结果。
- **后台双工作线程与安全密钥治理**：点云加载渲染（带代数防串扰与进度取消）与 VLM 请求均运行于独立 `QThread`；支持 `DASHSCOPE_API_KEY` 环境变量，默认不落盘明文密钥。
- **配套点云预处理脚本**：内置 `orgtxt2txt.py`（原始多列点云批量提取转换）与 `label_process.py`（多轮人工标注列前移合并）命令行工具。

---

## 快速开始

### 1. 环境要求

- **完整桌面 GUI 与三维查看**：Python `3.10` – `3.12`（受 `Open3D` 预编译轮子支持范围约束，推荐独立 Conda 环境 Python `3.12`）
- **仅运行无头核心、辅助脚本与单元测试**：Python `3.11` – `3.12`

### 2. 克隆与安装依赖

```bash
git clone https://github.com/Qua-Drant/P2Txt.git
cd P2Txt

# 推荐：新建独立 Conda 环境并安装完整运行依赖
conda create -n P2Txt python=3.12 -y
conda activate P2Txt
pip install -r requirements.txt
```

若仅需在服务器或 CI 无头环境运行辅助转换脚本与核心单元测试：

```bash
pip install -r requirements-dev.txt
```

### 3. 启动桌面程序并加载内置示例点云

仓库内置了开箱即用的轻量级城市街景合成点云 `examples/scene_1.txt`（共 520 个三维点，完整覆盖 `0–5` 六类语义标签且包含负坐标）：

```bash
python P2Txt_new.py
```

1. 点击左下角 **「加载点云文件 (.txt)」**，选择仓库内的 `examples/scene_1.txt`；
2. 左侧标签页自动展示渲染好的 **俯视图 / 正视图 / 侧视图**，切换至 **「三维视图」** 可启动 Open3D 窗口；
3. 配置 DashScope API 密钥后，点击右下角靛紫色主按钮 **「调用VLM分析场景」** 获取场景语义描述。

如需重新生成或自定义合成点云样本：

```bash
python examples/make_sample.py -o examples/scene_1.txt --seed 2026
```

---

## 点云数据流水线与格式规范

### 标准 5 列点云格式（GUI 输入）

`P2Txt_new.py` 接收以空格分隔的 5 列 `UTF-8`（兼容 `UTF-8 BOM` 与 `#` 注释行）文本文件，标签列兼容整数（如 `4`）及浮点整数格式（如 `4.00000000`）：

```text
x y z intensity label
```

预定义语义分类标签与配色映射如下：

| 标签 ID | 类别名称 | 颜色十六进制 | 说明 |
| :---: | :--- | :---: | :--- |
| `0` | `Other` | `#A9A9A9` | 其他地物 / 未知标签默认回退色 |
| `1` | `Buildings` | `#FF0000` | 建筑物立面与屋顶 |
| `2` | `Trees` | `#228B22` | 树木与植被冠层 |
| `3` | `Cars` | `#0000FF` | 机动车辆 |
| `4` | `Roads` | `#FFFF00` | 道路路面 |
| `5` | `Poles` | `#FFA500` | 路灯杆、电线杆等杆状物 |

### 端到端数据处理流水线

```text
原始点云 (.txt, ≥7 列)
   │
   ▼  python orgtxt2txt.py <raw_dir> [-o <out_dir>]
初始 5 列点云 (scene_<编号>.txt, 第 1/2/3/7 列 + 初始标签 0)
   │
   ▼  在 CloudCompare 等外部点云软件中人工分批标注（新增列存新标签，未改处为 NaN）
多列标注导出文件 (.txt, ≥6 列)
   │
   ▼  python label_process.py <annotated_multi_col.txt> <merged_5col.txt>
标准 5 列标注点云 (.txt, 最右侧非 NaN 标签依次前移合并至第 5 列)
   │
   ▼  python P2Txt_new.py
三正交二维投影渲染 + Open3D 三维交互查看 + 通义千问 VL-Max 多模态分析
```

### 辅助命令行工具用法

1. **原始多列点云提取转换（`orgtxt2txt.py`）**
   扫描输入目录中形如 `<前缀>_<编号>.txt` 的原始文件（自动跳过已生成的 `scene_<编号>.txt` 与含独立 `out` 词段的文件，并在写盘前执行整批重号冲突预检）：
   ```bash
   # 输出到独立目录（推荐）
   python orgtxt2txt.py path/to/raw_clouds -o path/to/converted_scenes

   # 或直接写回原目录
   python orgtxt2txt.py path/to/raw_clouds
   ```

2. **多轮标注列合并（`label_process.py`）**
   将 6 列及以上的点云文件右侧非 `NaN` 修订标签逐轮前移覆盖至第 5 列，输出标准 5 列 `.txt`：
   ```bash
   python label_process.py path/to/annotated_6col.txt path/to/final_5col.txt
   ```

---

## DashScope API 密钥配置与安全机制

使用 AI 场景分析需准备 [阿里云百炼（DashScope）](https://dashscope.console.aliyun.com/) API Key：

1. **解析优先级**：`界面输入框非空值` → `环境变量 DASHSCOPE_API_KEY` → `已勾选保存的本地配置`。
2. **推荐环境变量方式（免输入、零落盘）**：
   ```powershell
   # PowerShell
   $env:DASHSCOPE_API_KEY = "sk-your-dashscope-key"
   python P2Txt_new.py
   ```
   ```bash
   # Bash / macOS / Linux
   export DASHSCOPE_API_KEY="sk-your-dashscope-key"
   python P2Txt_new.py
   ```
   检测到环境变量且输入框留空时，输入框仅显示占位提示而**绝不会将环境变量回填进输入框**，防止误触持久化。
3. **默认不持久化明文密钥**：顶栏 **「记住密钥」** 复选框默认不勾选；未勾选状态下启动程序与保存界面设置时均会自动清除历史遗留的 `api_key` 配置项。

---

## 目录结构

```text
P2Txt/
├── P2Txt_new.py                 # PyQt6 桌面主程序（Linear 双主题 UI + 双工作线程调度）
├── p2txt_core.py                # 无头核心模块（点云校验加载、向量化配色、Agg 二维渲染、VLM 缩图）
├── orgtxt2txt.py                # 原始多列点云批量提取 CLI 工具
├── label_process.py             # 多列修订标签前移合并 CLI 工具
├── examples/
│   ├── make_sample.py           # 确定性城市街景合成点云生成脚本
│   └── scene_1.txt              # 开箱即用合成点云示例（520 点，含 0–5 全类别与负坐标）
├── docs/
│   └── images/                  # 界面与三视图定稿展示图片
├── tests/                       # 单元测试套件（核心无头单测 + PyQt6 offscreen 单测）
├── .github/workflows/ci.yml     # GitHub Actions 自动化持续集成流水线
├── requirements.txt             # 完整桌面运行依赖清单
├── requirements-dev.txt         # 轻量无头测试与辅助脚本依赖清单
├── ico.png                      # 应用程序窗口图标
├── LICENSE                      # MITNC-1.0 许可协议（源码可见）
├── README.md                    # 中文项目文档
└── README.en.md                 # 英文项目文档
```

---

## 自动化测试

```bash
# 语法编译检查
python -m py_compile P2Txt_new.py p2txt_core.py label_process.py orgtxt2txt.py examples/make_sample.py

# 运行全量单元测试（在安装 PyQt6 的环境下支持 offscreen 无窗口测试；无头环境自动跳过 GUI 用例）
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
```

---

## 许可协议

本项目采用 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`），属于源码可见（source-available）许可协议，而非 OSI 开源许可证。Copyright (c) 2025-2026 Qua-Drant。
