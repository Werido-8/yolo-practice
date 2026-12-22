# 09 · 一次接线图核心设备类别

## 合成场景与标准符号检查集

合成训练场景使用双母线和交错馈线模板。每图贴入三个孤立符号，加入导线、母线和近旁文字，随机改变方向、尺度、线宽和分辨率。训练种子为 `2026122201`。标准符号检查集用 `2026122202` 和单设备偏置支路模板，按类生成场景并轮换符号变体。两套数据分别保存于 `train/` 和 `standard_check/`，共用一份符号裁剪清单。断路器、隔离开关、接地开关各自的 10 张检查图均来自单个裁剪。该检查仅作合成条件下的类别覆盖辅助证据，不具备裁剪级独立性。

合成输入是 JSON 裁剪清单。每条记录包含唯一的 `symbol_id`、整数 `class_id`、相对于清单的 `path` 和裁剪文件的 `sha256`。可通过 `axis` 指定原图接线轴为 `vertical` 或 `horizontal`。裁剪转至竖向后，`terminals` 可设为 `both`、`top` 或 `bottom`。生成器从最外侧的墨迹行推断导线接点。合成框包住原裁剪墨迹及其自带的端子短引线，另接的场景导线不计入框。真实图按器件边界标注，外接引线通常排除，真实熔断器、避雷器和电流互感器与合成框的端子口径尚未逐例对齐，本轮保留原框。变压器占 65 个裁剪中的 51 个。合成训练按类各采 24 个框，各类轮廓变体数量仍有差异。每套输出含 PNG、YOLO 标签、逐图 `scenes.jsonl` 和 `summary.json`，记录合成标记、用途、随机种子、模板、变换、源文件摘要与实例数。

```powershell
.venv/Scripts/python.exe -m demo.synthetic_scenes --manifest <crop-manifest.json> --purpose train --count <image-count>
.venv/Scripts/python.exe -m demo.synthetic_scenes --manifest <crop-manifest.json> --purpose standard_check --count <images-per-class>
```

## 训练前评估基准

保留第 07 轮的物理页划分。P25 是同源冻结留出，P26 是排除的配套页。P57、P59 是既有同源内部选权页，其中 P59 与训练页 P24/P60 同属 `thermal_300mw`，P59 与 P60 均为该 300 MW 机组的 6 kV 1A/1B 厂用接线。P57/P59 的合并结果用于内部选权和开发对照，无法证明旧类在独立图族上的表现不变差。本轮冻结文件固定三张评估原图的像素摘要、参考框和评估参数，复核后的图族订正未用于重训或调参。冻结文件、收据和逐图结果位于本机 `runs/core_classes_review/`。冻结文件 SHA-256 为 `d898dd07243aebf50f5c6590b4d3e29d8a8297d9a3071bf1bed13070e5a21eae`。

```powershell
.venv/Scripts/python.exe -m demo.eval_core_classes freeze
.venv/Scripts/python.exe -m demo.eval_core_classes compare --output runs/core_classes_review/legacy_comparison.json
```

两套旧权重在同图上沿用置信度 0.25、同类 IoU ≥ 0.50 一对一匹配。每类报告 TP / FP / FN，逐图列出误报框、置信度和有重叠的最邻近参考框及 IoU。混淆矩阵按参考类别排列行，按预测类别排列列。同类命中入对角线，剩余预测按置信度从高到低与剩余异类参考框以 IoU ≥ 0.50 配对。背景行和列分别记录无法配对的预测与参考框。两套权重在各页的逐类计数均与第 07 轮记录一致。

## 真实样本与训练配置

沿用原有 ID 0–5，新增熔断器（6）和电流互感器（7）。从目录复核交付的 18 张教材原图（14 个图族）开始，核对 PNG、YOLO 标签、审阅文件和分组清单摘要，逐像素比对 PNG 与 PDF 原生嵌入图。18 张图与 P25、P26、P57、P59、P62 做了原图比对、感知哈希计算和缩略图目视复核。与 P25 最小哈希距离为 22/64，与 P57/P59 最小为 20/64。最接近的是 P63 与 P62（6/64），再核对两图的机组容量、母线电压及绕组接线，确认采用的是不同母图。用户图 27、28 与 P25 同图，已排除。去重距离及缩略图保留在本机 `runs/core_classes_data/`。

真实训练图使用 512 px 切片和 128 px 重叠，裁到设备时扩展切片以保留完整框。114 张真实训练切片和 64 张合成训练场景组成训练集。192 个合成框来自孤立裁剪池，单独计数。14 张选权切片取自 P57/P59，沿用原参考框。P25 未进入选权。标准符号检查为每类 10 张场景，只用于合成条件下的类别覆盖评估。

| ID | 类别 | 真实原图框 | 真实切片框 | 合成训练框 |
| ---: | --- | ---: | ---: | ---: |
| 0 | 断路器 | 185 | 451 | 24 |
| 1 | 隔离开关 | 221 | 580 | 24 |
| 2 | 变压器 | 71 | 188 | 24 |
| 3 | 发电机 | 24 | 42 | 24 |
| 4 | 接地开关 | 14 | 36 | 24 |
| 5 | 避雷器 | 16 | 39 | 24 |
| 6 | 熔断器 | 26 | 56 | 24 |
| 7 | 电流互感器 | 13 | 46 | 24 |
| | 合计 | 570 | 1,438 | 192 |

训练从六类 R4 的 `best.pt` 初始化。种子 42，CPU 6 线程，输入 512，批量 4，AdamW，初始学习率 0.001，预热 2 轮，计划 8 轮。每轮经 P57/P59 切片验证，由 Ultralytics 选择 `best.pt`。两张选权页的既有参考框覆盖 ID 0–3，切片指标只反映这四个有参考框的类别。切片数据索引 SHA-256 为 `590914647834f5013f281c60edb12cd64cde46dc4852dfd1682fc088c81a1636`。

```powershell
.venv/Scripts/python.exe -m demo.synthetic_scenes --manifest runs/standard_symbols/synthetic_manifest.json --purpose train --count 64
.venv/Scripts/python.exe -m demo.synthetic_scenes --manifest runs/standard_symbols/synthetic_manifest.json --purpose standard_check --count 10
.venv/Scripts/python.exe -m demo.core_classes_data
.venv/Scripts/python.exe -m demo.train --core-classes --name core_classes_r5 --epochs 8 --threads 6
```

训练退出码为 0，总用时 388.87 秒。第 8 轮取得最高内部选权 mAP50–95（0.86047），同轮 mAP50 为 0.9950。`best.pt` 的 SHA-256 为 `607b7e74f9a23771fc88322aab8867a93a3bc07166e8f89295172e84a0fc30ad`。本机训练日志为 `runs/core_classes_r5.log`，运行参数和摘要保存在 `runs/core_classes_r5/provenance.json`。[逐轮指标](09-core-classes-epochs.csv)

```powershell
.venv/Scripts/python.exe -m demo.eval_core_classes compare --candidate-profile demo/core_classes_config.json --candidate-provenance runs/core_classes_r5/provenance.json --standard-check runs/core_classes_synthetic/standard_check --output runs/core_classes_review/comparison_r5.json
```

## 整图对照与标准符号覆盖

| 图组 | 类别 | 五类 TP / FP / FN | 六类 TP / FP / FN | 八类 TP / FP / FN |
| --- | --- | ---: | ---: | ---: |
| P25 同源留出 | 断路器 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| P25 同源留出 | 隔离开关 | 0 / 3 / 0 | 0 / 3 / 0 | 0 / 3 / 0 |
| P25 同源留出 | 变压器 | 4 / 4 / 0 | 4 / 4 / 0 | 4 / 3 / 0 |
| P25 同源留出 | 发电机 | 0 / 0 / 1 | 1 / 0 / 0 | 1 / 0 / 0 |
| P25 同源留出 | 接地开关 | 0 / 0 / 2 | 2 / 4 / 0 | 2 / 0 / 0 |
| P25 同源留出 | 避雷器 | 0 / 0 / 2 | 0 / 0 / 2 | 0 / 0 / 2 |
| P57/P59 内部选权 | 断路器 | 17 / 14 / 0 | 16 / 1 / 1 | 17 / 2 / 0 |
| P57/P59 内部选权 | 隔离开关 | 8 / 0 / 0 | 8 / 1 / 0 | 8 / 0 / 0 |
| P57/P59 内部选权 | 变压器 | 8 / 6 / 0 | 8 / 2 / 0 | 8 / 0 / 0 |
| P57/P59 内部选权 | 发电机 | 4 / 0 / 0 | 4 / 1 / 0 | 4 / 0 / 0 |
| P57/P59 内部选权 | 接地开关 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| P57/P59 内部选权 | 避雷器 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

熔断器和电流互感器在三个固定评估页上无参考框，三套权重也均无该两类输出。P25 的两个水平接地开关仍命中，接地开关误报从六类的 4 个降为 0，两个避雷器仍漏检。P57/P59 的断路器命中从六类的 16 个升至 17 个，误报从 1 个增至 2 个，仍低于五类的 14 个。八类误报均在 P59，一处将发电机旁的斜引线报为断路器（0.508），一处将下方抽出式触头报为断路器（0.294）。八类权重保留为实验选项，不能作为低误报断路器检测器的替代。

| 类别 | 共用裁剪的合成检查场景数 | 五类 TP / FP / FN | 六类 TP / FP / FN | 八类 TP / FP / FN |
| --- | ---: | ---: | ---: | ---: |
| 断路器 | 10 | 4 / 3 / 6 | 4 / 0 / 6 | 5 / 0 / 5 |
| 隔离开关 | 10 | 1 / 5 / 9 | 0 / 3 / 10 | 4 / 5 / 6 |
| 变压器 | 10 | 1 / 4 / 9 | 0 / 4 / 10 | 2 / 4 / 8 |
| 发电机 | 10 | 3 / 1 / 7 | 3 / 1 / 7 | 10 / 2 / 0 |
| 接地开关 | 10 | 0 / 0 / 10 | 0 / 1 / 10 | 4 / 0 / 6 |
| 避雷器 | 10 | 0 / 0 / 10 | 0 / 0 / 10 | 0 / 0 / 10 |
| 熔断器 | 10 | 0 / 0 / 10 | 0 / 0 / 10 | 0 / 0 / 10 |
| 电流互感器 | 10 | 0 / 0 / 10 | 0 / 0 / 10 | 0 / 0 / 10 |

八类模型在合成检查中命中五类。三张电流互感器场景被匹配为变压器。避雷器、熔断器和电流互感器在合成检查中各为 0/10 命中。在相同的置信度 0.25、同类 IoU ≥ 0.50 条件下，这三类在合成训练场景上分别为 0/24，在真实训练切片上分别为 0/39、0/56、0/46。训练样本上的结果表明三类在本轮真实欠拟合，标记为未学会、暂不可用。选权所用 P57/P59 无 ID 4–7 的正例，mAP50–95 0.86047 不能反映这些类别的能力。[独立核验](independent/r5-verification.md)

逐页 TP / FP / FN、误报实例和按图组汇总的混淆矩阵保存在本机 `runs/core_classes_review/comparison_r5.json`。复核订正版 `comparison_r5_annotated.json` 添加了 P57/P59 的用途与图族说明，沿用原评估数值。P57/P59 的旧类结果限于这两张同源内部选权页，其中断路器相对六类多检出 1 个，也多误报 1 个。以图族计的跨图泛化和自动版面核验均未补测。

## 推理入口与回退

新权重通过 `--core-classes` 显式加载，校验权重 SHA-256 和类别顺序。八类配置中 ID 5–7 标记为 `unlearned`，这些类别的预测在生成设备与拓扑结果前屏蔽。`topology.json` 的模型信息记录类状态和 `suppressed_class_ids`。离线评估仍使用全部原始类别输出。原五类、六类权重可以分别通过 `--weights`、`--device-profile` 选用。省略模型选项时加载原三类默认权重。复核订正后 45 项单元测试通过。P57 的 `topology.json` 和 `source.png`、`devices.png`、`lines.png`、`topology.png` 已逐文件比对，均与上一轮默认输出逐字节一致。JSON 的 SHA-256 为 `99246f76631e8f37db7feb6a5cf7e2c972ddce9514a484e481a9c083ec71e05e`。

```powershell
.venv/Scripts/python.exe -m demo.infer development --drawing p057 --core-classes --output outputs/r5_core_p057
.venv/Scripts/python.exe -m demo.infer development --drawing p057 --weights runs/device_expansion/weights/best.pt --output outputs/r5_five_class_p057
.venv/Scripts/python.exe -m demo.infer development --drawing p057 --device-profile demo/device_classes_config.json --output outputs/r5_six_class_p057
```
