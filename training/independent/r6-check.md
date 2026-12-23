# R6 一次轻量复核（只读，未改代码、未重训）

范围：e00577c、2912d32、e01d578。结论：**无 Blocker，无 Major**；3 条 Minor。

## 1 泄漏 —— 通过
- 冻结早于训练：`holdout_selection.json` 20:01、`holdout_freeze.json` 20:09，训练开始（`args.yaml`）20:36，早于训练 27 分钟。两个 sha256 回执与文件当前哈希一致（`53c7f7f9…a240d`、`11ed7e4c…55e3`）。
- `python -m demo.r6_data verify`：29 张图（24 训练 + 5 留出）图像与标签哈希全部通过。
- `tiles.jsonl` 的 111 个切片：train 96、selection 3（p057/p059）、development 12（KUNYOU 7、SEC18C 5）。三个划分的图 ID 与来源组互不相交；manifest 中无来源组跨 train/holdout。训练切片不含 P25/P26/P62/P57/P59 和留出组。
- 素材包 05 目录：manifest 的 `source_file` 只来自 01–04 和下载件，无 05。
- 选权只用 P57/P59（`selection_drawings`）；留出组仅在训练结束后评估。

## 2 时序（tile_size 512→896）—— 依据成立，但“留出已被看过”
- 896 的来源：`inference_tile_size()` 只取 `split=="train"` 且非重复切片的窗长中位数，再取 32 的倍数。我从 `tiles.jsonl` 复算，train 窗长中位数 898.5，取 32 的倍数为 896，与 `device_profile.json` 一致。留出和选权切片不参与计算。
- 但文档第 11 号自述：P25 和留出组的 512 结果在改参数前已看过，触发条件是 P57/P59 与训练图的诊断。这一调整因此不算盲评：**P25 与素材包留出组应标注为“留出已被看过（tile_size 调整之后只复评一次）”**。11 号文档已写明，但 12 号文档与表格标题未重复标注（Minor-1）。
- 本地保留了 512 的原结果（`comparison_r6_tile512.json`）。

## 3 计数 —— 通过
- manifest 每图 `counts` 与标签文件逐图求和一致：训练 467 框、留出 74 框，0 处不一致。
- `dataset_summary.json`：R6 训练 CT 193 = R5 13 + R6 180（194 − 14 对合并，与 11 号文档一致），训练合计 39 图 1,019 框；留出 12 个指标切片 71 框（12+4+2+6+6+18+13+7+3），另有 3 个电动机框只留在冻结整图标注。
- 电动机：4 个训练框 `excluded_motor_instances=4`，模型类 ID 为 0–7、10、11、12，不含 9；profile 中电动机与负荷开关为 `unlearned`。
- Minor-2：CT 口径描述不一致。10 号文档写“上下叠放两圈算一个 CT”，训练标签实际每圈一框，再在 LINMAI 两图上由训练代码合并 14 对（194→180）。留出组 SEC 的 CT 3 框用原口径，没有合并。口径统一发生在训练派生层，不是标注层。对 R6 指标影响很小，但文档应说明留出 CT 未做合并。

## 4 复现 —— 通过
- 逐字执行 11 号文档的 `eval_core_classes compare` 命令（输出到临时目录，未覆盖 `runs/`）：退出码 0，生成的 JSON 与 `runs/core_classes_review/comparison_r6.json` 逐字段完全相等。
- 抽查文档表格与 JSON：P25 变压器 4/2/0、发电机 1/0/0、接地开关 1/0/1、避雷器 1/0/1、熔断器 0/3/0；P57/P59 断路器 17/0/0、隔离开关 8/0/0、变压器 8/0/0、发电机 2/0/2、避雷器 0/2/0，均一致。
- P57 默认入口（`demo.infer development --drawing p057`，不带 R6 选项）复跑：`topology.json` 与 4 张 PNG 与 `outputs/internal_p057` 逐字节一致；JSON SHA-256 为 `99246f76…e71e05e`，与 12 号文档一致。
- `python -m unittest discover -s tests`：70 个测试全部通过。（环境未装 pytest，用 unittest。）

## 5 公开提交 —— 通过
- 三个提交只含 .py/.md/.csv/.json；`git ls-files` 无图片、PDF、权重、DOCS 内容。`data/original_labels/`、`runs/`、`DOCS/` 均被忽略。
- 提交文本中的网址是公开下载来源链接，无厂内坐标、盘符路径或 P1 具体内容。

## 其他 Minor
- Minor-3：P59 与训练页 P24/P60 同属 300 MW 图族，选权用 P57/P59 既是选权集又是“内部评估”，约束力有限；文档已披露，指标表里宜继续标为“同源选权页”，不得作为泛化证据。
- 提示（非缺陷）：旧类 P57/P59 发电机 4→2、P25 接地开关 2→1 变差，合成标准检查旧类 TP 大幅下降；11 号文档已如实列出。

复核产物（临时、在仓库外）：`D:\Work\Orca-Runs\20261222-yolo-r6\chk\`。
