# REFACTOR_REPORT：P2Txt

日期：2026-12-06｜分支：`refactor/auto-cleanup`（基于默认分支 `master` 的 `2d734ff`）｜只在本地，未推送

## 分类
轻量工具（2025-08 点云标注转换小工具：PyQt6 GUI 主文件 + 2 个辅助脚本）。

## 检查级别
- L1：两个辅助脚本补单元测试，复制到临时目录跑 `unittest`。
- L2：主文件 `P2Txt_new.py`（905 行）只跑 `py_compile`。
检查脚本放在仓库外：`D:/01_Research/_repo-cleanup/_checks/p2txt_check.sh`（miniconda base，Python 3.12.13、numpy 2.3.1）。
基线结果：`py_compile` 全部通过（基线时没有测试，辅助脚本一导入就会去读 `/mnt/d/Area_22`，无法测试）。

## 本次自动执行（最多 5 项）
1. `label_process.py`：去掉写死的 `/mnt/d/Area_22/...` 路径和顶层直接执行的代码，改为函数加命令行参数（`python label_process.py <输入> <输出>`），计算逻辑不变；补单元测试
2. `orgtxt2txt.py`：去掉写死的 `/mnt/d/Area_22` 和顶层调用，改为命令行参数（`python orgtxt2txt.py <目录>`），`process_las_files` 逻辑不变；补单元测试
3. 新增 `requirements.txt`，列出代码实际导入的第三方包（不锁大版本）

## 高风险仅建议
1. **没有 LICENSE**：仓库公开但没有许可证。是否补由 Justin 决定，本次不自动添加。
2. **`P2Txt_new.py` 不解耦**：50 KB 的 GUI 文件把数据处理、渲染、调用 Dashscope 和界面写在一起，没有回归测试，本次不动。
3. **API Key 明文存储**：`P2Txt_new.py:300,328` 用 `QSettings` 把 Dashscope API Key 明文存到本机注册表或配置文件。已核查两次提交的历史中没有泄露 `sk-` 密钥。
4. **`orgtxt2txt.py` 的已知缺陷（本次保持原行为，未修）**：文件名没有 `_` 时 `filename.split('_')[1]` 抛 `IndexError`；输出文件 `scene_N.txt` 写回同一目录，第二次运行会把它当输入重新处理，因列数不足 7 列被覆盖成空文件。
5. `P2Txt_new.py:26` 写死 SimHei 字体，非 Windows 中文环境下图例会乱码。

## 建议
辅助脚本清理后可以推送分支、开 PR 合入 `master`；主文件维持现状。
