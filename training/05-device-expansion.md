# 05 · 设备类别扩展

## 样本和配置

沿用断路器、隔离开关、变压器三个类别的 ID，增加发电机和接地开关。用已训练过三类的 YOLO11n 权重初始化五类检测器。保留之前的三类权重用于同图对照。

| 用途 | 教材物理页 | 原图 | 切片 | 断路器 | 隔离开关 | 变压器 | 发电机 | 接地开关 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 训练 | P23、P32、P40、P42、P44、P45、P47 | 7 | 49 | 69 | 152 | 18 | 16 | 7 |
| 同源留出 | P27、P57、P59 | 3 | 18 | 17 | 8 | 9 | 5 | 4 |

接地开关仅来自两张训练原图，其中 P42 的 6 框属于同一组重复间隔。发电机和接地开关的类别边界见 [符号表](../data/symbol_catalog.csv)。未为裸接地标记、外形有歧义的互感器或不同结构的组合开关新增类别。

CPU 4 线程、输入 512、批量 4、种子 42、AdamW 初始学习率 0.001。使用本地的扩展数据目录，原训练数据与权重路径继续可用。扩展数据的源文件哈希在提取前校验，厂内最终测试图未用于这次训练和评测。

```powershell
.venv/Scripts/python.exe -m demo.dataset prepare --expanded
.venv/Scripts/python.exe -m demo.train --expanded --name device_expansion_repro --epochs 16 --threads 4
.venv/Scripts/python.exe -m demo.eval_device_expansion --weights runs/device_expansion/weights/best.pt --output runs/device_expansion_repro-comparison.json
```

## 实测与取舍

训练 16 轮，耗时 320.29 秒，退出码 0。权重 SHA-256 为 `954ed5e133550dc5a334f74c72861993ea671dad8a74e3a989b3502869ef79c6`。训练时用三张同源页生成的 18 个重叠切片选权重。整图比较以置信度 0.25、同类别 IoU≥0.50 一对一匹配。[逐轮指标](05-device-expansion-epochs.csv)

| 类别 | 整图参考框 | 三类模型正确 / 误报 | 五类模型正确 / 误报 |
| --- | ---: | ---: | ---: |
| 断路器 | 17 | 17 / 1 | 17 / 15 |
| 隔离开关 | 8 | 8 / 11 | 8 / 6 |
| 变压器 | 9 | 6 / 10 | 9 / 15 |
| 发电机 | 5 | 0 / 0 | 5 / 2 |
| 接地开关 | 4 | 0 / 0 | 0 / 0 |

三类模型没有发电机和接地开关类别。五类模型在 P57 找到了此前误报成变压器的两台发电机，其中一台仍叠有一个低置信度变压器框。P59 的断路器旁，若干抽出式触头被五类模型另报为断路器，贡献了大部分新增误报。P27 的四个接地开关全漏，其中两个水平样式与 P42 的训练样式差异明显。整图误报计数以开发参考框为准，未确认的形态也可能计入。五类模型保留为可选，默认继续加载三类权重。

本地输出见 `runs/device_expansion/whole_page_comparison.json`、`outputs/expanded_devices_p057/` 和 `outputs/expanded_devices_p027/`。厂内最终测试图继续封存。

训练时的标注脚本原字节保存在 runs/device_expansion/annotations_at_training.py。提交版仅清除了文件末尾的空行，已比对 Python 语法树一致。
