# 09 · 一次接线图核心设备类别

## 合成场景与标准符号检查集

合成训练场景使用双母线和交错馈线模板。每图贴入三个孤立符号，加入导线、母线和近旁文字，随机改变方向、尺度、线宽和分辨率。训练种子为 `2026122201`。标准符号检查集用 `2026122202` 和独立的单设备偏置支路模板，按类生成场景并轮换符号变体。两套数据分别保存于 `train/` 和 `standard_check/`。检查集只用于核对合成条件下的类别覆盖，同一符号裁剪可在不同场景中复用。

合成输入是 JSON 裁剪清单。每条记录包含唯一的 `symbol_id`、整数 `class_id`、相对于清单的 `path` 和裁剪文件的 `sha256`。可通过 `axis` 指定原图接线轴为 `vertical` 或 `horizontal`。裁剪转至竖向后，`terminals` 可设为 `both`、`top` 或 `bottom`。生成器从最外侧的墨迹行推断导线接点。每套输出含 PNG、YOLO 标签、逐图 `scenes.jsonl` 和 `summary.json`，记录合成标记、用途、随机种子、模板、变换、源文件摘要与实例数。

```powershell
.venv/Scripts/python.exe -m demo.synthetic_scenes --manifest <crop-manifest.json> --purpose train --count <image-count>
.venv/Scripts/python.exe -m demo.synthetic_scenes --manifest <crop-manifest.json> --purpose standard_check --count <images-per-class>
```

## 训练前评估基准

保留第 07 轮的物理页划分。P25 是同源冻结留出，P26 是排除的配套页。P57、P59 是既有内部选权页。本轮冻结文件固定三张评估原图的像素摘要、参考框和评估参数。冻结文件、收据和逐图结果位于本机 `runs/core_classes_review/`。冻结文件 SHA-256 为 `d898dd07243aebf50f5c6590b4d3e29d8a8297d9a3071bf1bed13070e5a21eae`。

```powershell
.venv/Scripts/python.exe -m demo.eval_core_classes freeze
.venv/Scripts/python.exe -m demo.eval_core_classes compare --output runs/core_classes_review/legacy_comparison.json
```

两套旧权重在同图上沿用置信度 0.25、同类 IoU ≥ 0.50 一对一匹配。每类报告 TP / FP / FN，逐图列出误报框、置信度和有重叠的最邻近参考框及 IoU。混淆矩阵按参考类别排列行，按预测类别排列列。同类命中入对角线，剩余预测按置信度从高到低与剩余异类参考框以 IoU ≥ 0.50 配对。背景行和列分别记录无法配对的预测与参考框。两套权重在各页的逐类计数均与第 07 轮记录一致。

| 图组 | 类别 | 五类 TP / FP / FN | 六类 TP / FP / FN |
| --- | --- | ---: | ---: |
| P25 同源留出 | 断路器 | 0 / 0 / 0 | 0 / 0 / 0 |
| P25 同源留出 | 隔离开关 | 0 / 3 / 0 | 0 / 3 / 0 |
| P25 同源留出 | 变压器 | 4 / 4 / 0 | 4 / 4 / 0 |
| P25 同源留出 | 发电机 | 0 / 0 / 1 | 1 / 0 / 0 |
| P25 同源留出 | 接地开关 | 0 / 0 / 2 | 2 / 4 / 0 |
| P25 同源留出 | 避雷器 | 0 / 0 / 2 | 0 / 0 / 2 |
| P57/P59 内部选权 | 断路器 | 17 / 14 / 0 | 16 / 1 / 1 |
| P57/P59 内部选权 | 隔离开关 | 8 / 0 / 0 | 8 / 1 / 0 |
| P57/P59 内部选权 | 变压器 | 8 / 6 / 0 | 8 / 2 / 0 |
| P57/P59 内部选权 | 发电机 | 4 / 0 / 0 | 4 / 1 / 0 |
| P57/P59 内部选权 | 接地开关 | 0 / 0 / 0 | 0 / 0 / 0 |
| P57/P59 内部选权 | 避雷器 | 0 / 0 / 0 | 0 / 0 / 0 |
