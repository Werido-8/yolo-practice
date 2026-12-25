# R7 数据：新类、gemini 素材、公开下载、合成对齐与冻结

日期 2026-12-23。脚本为 `demo/r7_data.py`（来源分组、渲染、去重、冻结、构建）和 `demo/r7_training.py`（汇总、合成对齐、切片），
测试为 `tests/test_r7_training.py`。图像、下载件、标签、清单、封存登记都只放在本地
（`DOCS/`、`data/`、`runs/` 已被 Git 忽略）。本文只记录方法和统计，不含图纸、坐标、文件哈希或厂站名称。

## 1. 类别决定

类别 ID 沿用 `data/symbol_catalog.csv`，R7 新增 13–17。R7 模型输出 14 类，对应 catalog ID 0–12 和 15。

| ID | 类 | R7 | 依据与理由 |
|---:|---|---|---|
| 0–7 | 断路器、隔离开关、变压器、发电机、接地开关、避雷器、熔断器、电流互感器 | 学习（沿用 R6） | 巩固旧类 |
| 8 | load_switch 负荷开关 | 实验启用 | 训练用的真实框只来自一个图族（ABB SFG），外形与隔离开关的小开口相近 |
| 9 | motor 电动机 | 实验启用 | 来自 MNS-E、ABB MNS 和教材 P60/P66 等 5 个图族；必须有 M 标记。ABB SFG 的电动操作机构 M 圈不标为电动机，作为难负样本 |
| 10–12 | 电压互感器、电抗器、电容器 | 学习（沿用 R6） | 补充了真实样本 |
| 13 | earth 接地符号 | 暂缓 | GB/T 4728.2-2018 S00200。单独的接地符号不是设备；避雷器和接地开关的框已包含各自的接地标志 |
| 14 | resistor 电阻器（含 NGR） | 暂缓 | GB/T 4728.4-2018 S00555。本轮真实图里几乎没有样本，只有合成图中有 |
| 15 | contactor 接触器 | 实验启用 | GB/T 4728.7-2022 第 28 页 S00284。框住带 d 形半圆的触点，不框线圈。来自 MNS-E、ABB MNS、LINMAI、MECAN、PEOPLE 共 5 个图族 |
| 16 | cable_termination 电缆终端头 | 暂缓 | 同一个开口 ▽ 在 gemini 中压方案里表示电缆头，在 SGCC 低压出线和 LINMAI 中表示出线端，局部外观无法区分。已标的框保留在标注里，但不参加训练（也不做遮挡） |
| 17 | outgoing_feeder_end 出线端 | 暂缓 | DL/T 5028.3，原因同 16 |

消弧线圈（ASC）在视觉层并入电抗器 11。`工程制图标准/变压器` 的 7 张表是 DL/T 5028.3-2015 第 6.2 节
表 6.2.3 的摘录，电机图形符号表也一样，都只作核对参考，不增加新信息。

## 2. 真实框统计（R7 正式数据集）

切片后的统计按类给出，括号内是 source_family 数。选权和开发集只在训练后使用。
"合成（对照组）"一列只出现在合成对照组的数据集里，正式训练没有使用（见第 5 节）。

| 类 | 训练 | 选权 | 开发（留出） | 其中 gemini 训练 | 合成（对照组） |
|---|---:|---:|---:|---:|---:|
| circuit_breaker | 412 (25) | 36 (4) | 37 (2) | 65 | 35 |
| disconnector | 250 (14) | 25 (3) | 9 (2) | 14 | 25 |
| transformer | 80 (15) | 14 (5) | 4 (1) | 1 | 11 |
| generator | 24 (7) | 4 (2) | 0 | 0 | 6 |
| earthing_switch | 90 (13) | 21 (4) | 5 (2) | 39 | 14 |
| surge_arrester | 95 (14) | 27 (3) | 17 (2) | 26 | 0（不合口径，遮挡） |
| fuse | 125 (14) | 21 (3) | 24 (3) | 31 | 23 |
| current_transformer | 384 (13) | 36 (3) | 69 (2) | 173 | 42 |
| load_switch | 17 (1) | 12 (2) | 8 (1) | 0 | 4 |
| motor | 38 (5) | 8 (1) | 3 (1) | 0 | 9 |
| voltage_transformer | 55 (8) | 3 (2) | 11 (2) | 34 | 13 |
| reactor | 16 (4) | 8 (1) | 6 (1) | 0 | 4 |
| capacitor | 42 (5) | 13 (2) | 17 (2) | 0 | 7 |
| contactor | 161 (5) | 48 (1) | 0 | 0 | 10 |
| cable_termination（暂缓） | 55 (4) | 12 (1) | 10 (1) | 51 | 0 |

- **图纸数：** 训练 59 张，来自 27 个 source_family：
  - R5 教材 18 张，其中 P60/P66 补标了电动机；
  - R6 训练 24 张，其中 15 张按 R7 重标，补了接触器等；
  - R7 新增 17 张。
- **选权 8 张：**
  - 独立图族 3 张：LZGW、Yineng、SECTOS；
  - 同族选权 3 张：MNS-E p015/p017、SFG p004b；
  - R5 的 P57/P59。
- **开发 9 张：**
  - R6 留出 5 张：KUNYOU、SEC18C；
  - R7 新来源留出 4 张：GM_SGCC_SD。
- **切片：**
  - 训练切片 229 片，包括 40 片 R6 规则的重复片，以及 27 片无框难负样本（见第 6 节）；
  - 选权 28 片，开发 29 片；
  - 推理窗仍为 896（取不重复、带框训练窗的中位数）。
- **选权集的局限：** 电动机、接触器、负荷开关在选权集中的正样本主要来自同族选权页，这些页不作泛化证据，做法与 R6 的 P57/P59 先例相同。接触器在开发集里没有参考框。
  这些同族页也参与了逐轮选权，检查点选择可能因此有偏，详见 `13-r7-training.md` 第 8 节。R8 起选权集必须按图族与训练集不相交。

## 3. gemini 素材逐页用途

| 页 | 图族 | 用途 |
|---|---|---|
| 01 正泰中压方案 ×2 | GM_CHINT_MV | 训练（CT） |
| 01 UniGear 方案 ×4 | GM_ABB_UNIGEAR | 训练（断路器、电流互感器、接地开关、电压互感器等，已标注） |
| 01 MVnex ×4 | GM_SCHNEIDER_MV | 训练（同上，已标注） |
| 02 毅能 TBBZ | GM_YINENG_TBBZ | 选权（电抗器、电容器、避雷器） |
| 02 德勒 TBB10 | GM_DELLE | 排除：目录页分辨率低，符号仅 8–20 px |
| 02 安科瑞 AZCL | GM_ACREL | 排除：补偿控制接线，属二次回路 |
| 02 兰州长城 35kV | GM_LZ_GREATWALL | 选权 |
| 03 施耐德火电 PC/MCC ×2 | GM_SCHNEIDER_PLANT | 排除：符号小于标注尺度，电动机只画成无标记的 kW 圈 |
| 03 德勒 GCK MCC ×2 | GM_DELLE | 排除：分辨率低 |
| 04 国网山东典型设计 ×4 | GM_SGCC_SD | 新来源整组留出（holdout_r7） |
| 05 独立工程 CAD ×2 | – | 封存，未打开，只计算了原始字节的哈希。角色分别为 external_val 和 test_b |
| 06 UniGear 图例 | – | 只作参考 |

- gemini 训练页新增的真实框：CB 65、DS 14、TR 1、ES 39、SA 26、FU 31、CT 173、TV 34、CH 51（暂缓）。
- 电机符号表、二次接线表、零散教材 PNG 和 YOLO94E 压缩包不使用。

## 4. 公开下载

只取公开资料，失败也照实记录。没有绕过 TLS、403 或浏览器检查，也没有上传任何内容。来源和原件 SHA-256 记录在本地 `DOCS/r7_downloads/sources.csv`。

| ID | 链接 | 结果 |
|---|---|---|
| ABB_SFG | https://library.e.abb.com/public/8a16f109556148ff9f0bcb275022a859/1YXA000013_SF6_Catalogue_ZH_REV%20B_STC%2011-2020.pdf | 成功；p4 环网单线图，p004a 训练、p004b 同族选权 |
| ABB_SECTOS | https://library.e.abb.com/public/75d760b3bcd24d0d99440570d3038cb3/Sectos_Catalogue_ZH_1YHA000354_REV%20D%2012-2021.pdf | 成功；p5 负荷开关应用图，用于选权 |
| ABB_MNSE | https://library.e.abb.com/public/d893984657a549d59f47b4ad31714a17/1SXF900003C2004_072011_MNS-E.pdf | 成功；电动机回路方案表，6 页训练、p015/p017 同族选权 |
| ABB_MNS2 | https://library.e.abb.com/public/0047ce7b57df488e9a2d646ef2830411/1SXF900001C2006_082014_MNS2.0.pdf | 成功；与素材包 ABB 是同一本样本，不重复加入 |
| ABB_MCC_GUIDE | https://new.abb.com/docs/librariesprovider84/lpls/mns-mcc-%E5%BA%94%E7%94%A8%E6%8C%87%E5%8D%97.pdf?sfvrsn=2 | 成功；无单线页 |
| ABB_UNIGEAR | https://library.e.abb.com/public/5c7a75dcfd52cd78c1257b1300573b86/UniGear%20ZS1%20Specification_Rev.%20H.pdf | 成功；与 gemini UniGear 同源，归为同组 |
| DANOTHERM_NER | https://astrolkwx.com/wp-content/uploads/NER-Product-catalogue.pdf | 成功；无可用单线页 |
| SIEMENS_NXAIRS | https://assets.new.siemens.com/siemens/assets/api/uuid:5b3b6ace-f1fc-487e-af53-d1b4197d0dd1/nxairs-lp-sample-cn.pdf | 成功；只有二次图和尺寸图 |
| ABB_1SFC132013 | https://library.e.abb.com/public/f0d0de05bd5811b5c1257e1b00410a58/1SFC132013B2001.pdf | 成功；只有对比表 |
| SIEMENS_8DJH | https://assets.new.siemens.com/siemens/assets/api/uuid:2de02ed9-0f92-4f17-be19-7ccbaabfdbb4/8djh-12-2022-10-cn.pdf | 失败：TLS 握手失败 |
| ABB_SAFERING | https://library.e.abb.com/public/6947c5d17d90446aa229c943310cbdeb/D750%20SafeRing-SafePlus%20Air%2012kV%20630_Catalogue_ZH_1YVA000027_REV%20A_02-2026_web_26.02.10.pdf | 失败：HTTP 403 |
| RENLE_GCS | https://www.renle.com/DEMO/download/BOOK/ALBUM/Y-GCS.pdf | 失败：HTTP 404 |
| RENLE_RNMV | https://renle.com/upload/202505/20250506152047867.pdf | 失败：5 个搜索结果链接均为 HTTP 404 |
| SEC_MNS | https://www.shanghai-electric.com/group/upload/resources/file/2025/04/30//111173.pdf | 失败：HTTP 521 |
| SEC_SVC | https://www.shanghai-electric.com/group/upload/resources/file/2025/04/30//111224.pdf | 失败：TLS 握手失败 |
| CNC_KYN28 | https://cncele.com/uploads/KYN28-12-Metalclad-AC-Enclosed-Switchgeare.pdf | 失败：HTTP 301 后 TLS 握手失败 |
| CNC_HXGN15 | https://cncele.com/uploads/HXGN15-Ring-Main-Unit.pdf | 失败：TLS 握手失败 |
| EATON_HRG | https://www.eaton.com/content/dam/eaton/services/eess/eess-documents/vol12-tab16.pdf | 失败：HTTP 403 |

素材包中未标注的候选页（如 CN06/07）本轮仍未标注。

## 5. 火电厂合成素材包：映射、口径对齐与对照

素材包为 22 张 PNG、373 个框、18 个视觉类。各类按英文名映射到 catalog，不沿用包内 ID：

| 包内名 | R7 类 | 处理 |
|---|---|---|
| breaker / disconnector / transformer / generator / earthing_switch / fuse / current_transformer / capacitor / voltage_transformer / reactor / motor / contactor | 同名 catalog 类 | 去引线后收紧到墨迹 |
| load_break_switch | load_switch | 同上 |
| surge_arrester | surge_arrester | 18 个全部遮挡：包内避雷器或者没有接地，或者经一段引线才接地，与我们"避雷器框含自身接地标志"的口径不符；切片避开这些区域 |
| ground / resistor（含 NGR）/ cable_termination / outgoing_terminal | 13 / 14 / 16 / 17 | 暂缓类，丢弃（32 / 16 / 20 / 27 框） |

- **口径对齐：** 去掉沿同一轴进入框的直引线，判定条件是至少 3 行或列连续的细线（宽度小于 4 px），且中心偏差不超过 0.5 px；然后收紧到墨迹。共有 260 个框被改动。
  - 第一版规则能把 1 px 宽的 45° 刀片裁到塌缩，所以改用"连续 3 线"的判据，并用单元测试覆盖。
  - 已开始的合成对照组随之重跑。
- **混入比例：** 每类合成框不超过该类真实训练框的 25%，按整片贪心选取，最终保留 84 片候选中的 50 片。合成框单独计数，从不计入真实框，也从不用于选权、开发或测试。
- **同配置 20 轮对照：**
  - 配置与正式训练相同，从 R6 best.pt 起训，两组都不含难负样本片；
  - 评估口径为 896 窗、置信度 0.25、IoU 0.5、一对一匹配；
  - 只看真实留出（P25、R6 留出、R7 新来源留出）。R6 留出不评负荷开关和接触器，原因是 R6 标注时这两类还不存在，SEC 页上有未标注的接触器。

| 留出 | 纯真实 TP/FP/FN | 加合成 TP/FP/FN |
|---|---|---|
| P25 | 7/6/2 | 6/13/3 |
| R6 留出 | 39/9/35 | 47/11/27 |
| R7 新来源留出 | 57/73/79 | 54/100/82 |
| 合计 | 103/88/116 | 107/124/112 |

- **结论：** 加合成后 TP 多 4 个，FP 多 36 个。P25 丢了 1 个接地开关；R7 新来源留出上变压器、断路器、发电机的误报增加。唯一明显的收益是 KUNYOU 电容器（4 → 13 个 TP）。
- **正式训练不混入合成。** 只有合成样本的类（接地、电阻、出线端）不启用。

## 6. 无框难负样本片

从 20 轮纯真实对照组的选权页诊断发现，竖排文字和表格里的 "10KV"、"3×120" 等字符被误报为变压器（LZGW 页上 26 个误报中的大部分）。
因此正式数据集加入了无框切片：
- 只从 R7 清单中"全部启用类穷尽标注"的训练图上取，每张最多 2 片；
- 窗口尺度与该图的标注切片相同，墨迹比例不低于 3%，且不与任何框（包括暂缓类）相交；
- 共 27 片，主要是表格、型号和侧边竖排文字；
- 这些片不重复，也不参与推理窗计算。

这一调整依据的是选权页诊断，不是留出页。

## 7. 冻结与封存

- **冻结顺序：** 先冻结选权和留出的图像选择（`split_selection.json`），再冻结参考框（`split_freeze.json`），两者都有 `.sha256` 回执。R7 清单记录 `split_freeze_sha256`。
- **R6 原标签核对：** 15 张 R6 图按 R7 重标；去掉新增类后，与 R6 原标签逐框一致。
- **封存登记：** 在本地 `data/manifest.csv` 中的封存项包括：
  - gemini 05 的两张 CAD 图；
  - 一套合成 CAD 风格压力测试集（Test-S2）。
- **封存拒绝：** 封存项按路径和哈希拒绝，覆盖 Web 上传、命令行推理和复核合并。拒绝信息会写明命中的封存角色（external_val、Test-B、Test-S2）。
- **Test-S2 评分规则：** 已在冻结前写入 `demo/eval_test_s2.py`，R7 冻结后只运行一次。
