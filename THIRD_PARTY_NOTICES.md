# 上游和第三方组件

海岸巡逻自动赶海的两个 ONNX 模型由 [YbwElysia](https://github.com/YbwElysia) 训练，位于 `resource/model/beachcombing/`。赶海场景、标注类别与检测基准见 [Petit-Dataset 赶海子页面](https://github.com/YbwElysia/Petit-Dataset/blob/b3e24249113365f67865aaf22603b2b0b736afb9/docs/beachcombing.md)。

- `beachcombing_det.onnx` 基于 [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) 的 15 类检测器，由 [full_yolov8n_960](https://github.com/YbwElysia/Petit-Dataset/tree/b3e24249113365f67865aaf22603b2b0b736afb9/models/full_yolov8n_960) 导出，使用 960 × 544 输入、FP16 卷积参数和 FP32 输入输出。模型元数据标注 [AGPL-3.0](https://www.ultralytics.com/license)。全图检测和局部复核共用这一份权重。
- `beach_seg.onnx` 为独立训练的地形分割模型，采用 MobileNetV2 风格的编码器与多尺度特征金字塔融合，输入为 320 × 192，输出其他、深海、浅滩和沙滩四类像素。模型使用 FP32。

作者 YbwElysia 已授权这两个导出的 ONNX 权重随 MaaPetit 按 [AGPL-3.0](LICENSE) 分发。该授权仅适用于上述两个模型权重。数据集的使用范围见 [Petit-Dataset 的版权声明](https://github.com/YbwElysia/Petit-Dataset/blob/b3e24249113365f67865aaf22603b2b0b736afb9/README.md#copyright--compliance)。发行包不含训练视频和标注数据，游戏素材的权利归相应权利人。

自动钓鱼的咬钩图标模板（`resource/image/fishing/bite_icon.png`，按 `1280×720` 等比缩放）及鱼线变红防断线与状态切换思路参考 [mywen35-beep/XXB](https://github.com/mywen35-beep/XXB)（GPL-3.0，许可证见 `licenses/Routes-GPL-3.0.txt`）。具体 Python/OpenCV 识别实现与 MaaFramework 动作流程在本项目中独立编写。

地图标记参考 [Whimbox](https://github.com/nikkigallery/Whimbox/tree/2a75df818c28e9f4af2b3e81c0db12d7694a20d1) 的美鸭梨接口、坐标转换和 Snappy 解码实现（GPL-3.0，许可证见 licenses/Routes-GPL-3.0.txt）。透明遮罩和 Tauri 登录界面在本项目中实现。

共鸣记录接口和导出格式参考 [Gongeo Petit Planet Tracker](https://github.com/dastrokes/gongeo.us-nikki-tracker)。内置卡池目录、中文物品名及星级摘取自该项目，更新于 2026-10-31；采用 MIT 许可，全文见 `licenses/Gongeo-MIT.txt`。

衣柜读取与祝福闪光整理在全量扫描阶段使用的无边框超长竖屏（`1440 × 5760`）窗口拉伸与恢复思路参考 [CountingMomo](https://github.com/ChanIok/CountingMomo)（作者 ChanIok），具体窗口管理、坐标归一化及卡片识别逻辑由本项目独立实现。

本项目代码采用 AGPL-3.0-only，全文见根目录 `LICENSE`。第三方组件、图片和模型保留各自的权利与许可。本文件列出主要来源，不替代各组件的许可证或完整的依赖许可核查。

部分路线及匹配截图经适配后用于 MaaPetit，来源见 README 的“来源与致谢”。相关上游仓库采用 GPL-3.0，许可证见 `licenses/Routes-GPL-3.0.txt`。游戏截图与地图用于界面识别和路线定位，《星布谷地》的名称及相关游戏素材权利归相应权利人。

桌面客户端基于 [MistEO/MXU](https://github.com/MistEO/MXU) v2.7.1，许可证见 `licenses/MXU-AGPL-3.0.txt`。分发修改后的客户端须遵守 AGPL-3.0 并提供对应源码。

项目使用 [MaaXYZ/MaaFramework v5.14.2](https://github.com/MaaXYZ/MaaFramework/tree/v5.14.2) 的预编译动态库和同版本 Python bindings，许可证见 `licenses/MaaFramework-LGPL-3.0.md`。SDK 所附 MaaAgentBinary 许可证保留在对应目录。

发布运行环境包含 CPython 3.12.10、maafw 5.14.2、MaaAgentBinary 1.0.1、NumPy 1.26.4、OpenCV-Python 4.10.0.84、SciPy 1.13.1 和 StrEnum 0.4.15。各组件的许可证保留在嵌入式 Python 目录、wheel 的 `.dist-info` 或库目录；嵌入式 Python 与 MaaFramework SDK 的下载地址和校验值见 `build/runtime.lock.json`，Python wheel 锁与校验值见 `pyproject.toml` 和 `uv.lock`。

`resource/model/ocr/` 中的模型和字典来自 [MaaCommonAssets 的 PP-OCRv6 small 模型](https://github.com/MaaXYZ/MaaCommonAssets/tree/dabcd4681ac990dc4361de26416d986abd80e4aa/OCR/ppocr_v6/small)。模型文件与该版本一致，字典仅转换为 Windows 换行符。MaaCommonAssets 采用 MIT 许可，模型源自 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)（Apache-2.0）；许可证分别见 `licenses/MaaCommonAssets-MIT.txt` 和 `licenses/PaddleOCR-Apache-2.0.txt`，来源、版本和校验值见 `build/resource-models.lock.json`。

JS 和 Rust 依赖的精确版本见 `client/pnpm-lock.yaml` 和 `client/src-tauri/Cargo.lock`。打包时收集依赖附带的许可证，保存至发布包的 `licenses/dependencies/`，清单见该目录的 `index.json`。

`resource/image/blessing/` 的祝福闪光识别图片来自 [The Petit Planet Wiki](https://infinitynikki.wiki/)，保留透明底原图，各条目的来源链接和校验值记录在该目录的 `index.json`；游戏素材权利归相应权利人。

祝福闪光种类与颜色模型基于 [TorchVision](https://github.com/pytorch/vision) 的 MobileNetV3 Small 预训练权重进行迁移训练，使用游戏图标、界面合成图及本地识别截图。TorchVision 采用 BSD-3-Clause 许可，全文见 `licenses/TorchVision-BSD-3-Clause.txt`。等级与角标模型由本项目训练，模型和标签的校验值记录在 `build/resource-models.lock.json`。

搭配计算的服装属性、成长曲线、套装及关卡资料参考[无暖助手](https://nuan5.pro/score-calculate)，按本地游戏物品目录中的名称、部位和明确的变色对应关系建立映射。评分逻辑由本项目独立实现，参考该站公开的属性、标签、加成和取整规则。资料日期、来源链接及参考脚本的 SHA-256 记录于 `resource/data/wardrobe_scoring.json`；游戏数据权利归相应权利人。

`resource/data/cuisine_ingredient_icons.npz` 的料理食材识别缩略图由 `scripts/build_cuisine_atlas.py` 依据 `client/src/data/aggregatorWikiIcons.json` 从 [星布谷地 BWIKI](https://wiki.biligame.com/xbgd/) 公开图标缩略生成，仅用于本地离线食材视觉识别；相关游戏图标与数据权利归相应权利人。
