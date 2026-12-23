# R6 数据：素材包、公开下载、标注、去重与留出冻结

日期 2026-12-22。脚本 `demo/r6_data.py`，测试 `tests/test_r6_data.py`。图像、下载件、裁剪、标签、清单都只在本地
（`DOCS/`、`data/original_labels/`、`runs/` 已被 Git 忽略），本文只记方法与统计。

## 1. 来源分组（source_family）

素材包 `一次接线图训练与测试素材包` 01–04 目录共 39 张候选，05 目录 10 张只用于核对类别，不进训练也不进验证。
同目录下另有 `一次接线图训练与测试素材包_gemini`，不在任务书范围内，本轮未使用。

| source_family | 来源 | 候选 | 已标 | 去向 |
|---|---|---:|---:|---|
| KUNYOU | KUNYOU1、KUNYOU2 | 4 | 4 | 内部留出 |
| SEC18C | SEC | 1 | 1 | 内部留出 |
| ABB_MNS | ABB | 11 | 8 | 训练 |
| HEAG_KYH1 | HEAG | 8 | 4 | 训练 |
| MECAN_KYN | MECAN | 7 | 3 | 训练 |
| WANKONG_KYN | WANKONG | 3 | 2 | 训练（P092 配置表用于确认 TV／变压器） |
| TBB_HUAPU | HUAPU | 1 | 1 | 训练 |
| CHINT_CAP | TBB_EXTRA | 2 | 2 | 训练 |
| TUP_CAD | TUP | 2 | 0 | 训练候选；与 `DOCS/autocad-电气设计从入门到精通.pdf` 同源，归同一组 |
| DL_LINMAI | 下载 LINMAI | 3 | 3 | 训练 |
| DL_PEOPLE | 下载 PEOPLE | 1 | 1 | 训练 |
| DL_JS_KYN_WEB | 下载 CN06 和 CN07（两站页面图片相同，合为一组） | 29 | 0 | 训练候选 |
| DL_FJXF | 下载 CN08 | 6 | 0 | 训练候选 |
| DL_SHUIZHISHI | 下载 CN03（图 1 为图例，只作参考） | 2 | 0 | 训练候选 |
| DL_XINNENG | 下载 CN09 | 2 | 0 | 训练候选（环网柜符号存疑，整页待核验） |

HUAPU 和 LINMAI 的 TBB 方案与 KUNYOU 的典型 TBB 方案体裁相近，但图纸不同。去重时没有命中（见第 4 节），所以留出组不受影响。

## 2. 公开下载（下载窗口约 30 分钟）

只下载了公开资料，没有上传任何内容。PDF 只取一次接线页，按 360 dpi 渲染并裁到一次图区域。

| ID | 链接 | 状态 | 取用页／图 | 原件 SHA-256 |
|---|---|---|---|---|
| CHINT | https://elec.chint.com/upload/ueditor/file/20160908/1473302139107166.pdf | 失败：TLS 握手失败，HTTP 返回空回复 | – | – |
| EATON | https://www.eaton.com/content/dam/eaton/products/utility-and-grid-solutions/capacitor/ex-7l-ex-7li-capacitor/Eaton-ex-7l-ex-7li-capacitor-catalog-zh-cn.pdf | 失败：HTTP 403 | – | – |
| SHENHENG | https://chshdl.com/static/upload/file/20220808/1659947837824593.pdf | 失败：返回站点首页 HTML，不是 PDF | – | – |
| PEOPLE | https://www.chinapeople.com/chanpin/diya/4/4/RDJR6-ZX/RDJR6-ZX.pdf | 成功 | p6 | 215d03c0…35ed2b |
| LINMAI | http://www.cnlinmai.com/%E6%9E%97%E8%BF%88%E7%94%B5%E6%B0%94.pdf | 成功（HTTPS 证书不受信，改走 HTTP） | p38、p58（2 块） | 8726d713…6aa44a |
| KYN_MANUAL | https://www.manuallib.com/download/DC29F4E1580F26C9E56AC7AAF07B18EB.pdf | 失败：403 浏览器验证页 | – | – |
| CN03 | https://www.shuizhishi.cn/c/2020-04-09/524201.shtml | 成功 | 图 1–3 | 8d281140…c73465 |
| CN05 | https://www.xfthdq.com/products_details/55.html | 失败：图片主机拒绝 TLS 和 HTTP | – | – |
| CN06 | http://www.chjsjgecc.com/html/cpzs2/Prod_12.htm | 成功（HTTP） | 13 张方案图 | 492b3572…19ef01 |
| CN07 | https://www.jsliyang.cn/Mobile/MProducts/kyn28a24zz_page1.html | 成功 | 16 张方案图 | 9a9e14be…1f1295 |
| CN08 | https://zh.fjxfdq.com/show/product-18.html | 成功 | 6 张方案图（照片、logo、二维码已丢弃） | fd2da2bd…f9535 |
| CN09 | https://xin-neng.com/wp-content/uploads/2022/03/Brochure_Prefabricated-Substation-XinNeng.pdf | 成功 | p4（2 块） | 16d6d851…4662d |

完整 SHA-256、裁剪坐标和每张 PNG 的哈希由 `render` 写入本地 `DOCS/r6_downloads/sources.csv` 与 `drawings.csv`；源码中也保留了下载记录（`DOWNLOAD_ATTEMPTS`）。

## 3. 内部留出（训练前冻结）

整组留出 KUNYOU 和 SEC18C，共 5 张图、74 框，覆盖电容器 13、断路器 12、电流互感器 3、隔离开关 4、接地开关 2、
熔断器 18、电动机 3、电抗器 6、避雷器 6、电压互感器 7。这是同体裁内部开发验证，不称独立测试。
原有的冻结评估 P25 和 P57/P59 继续沿用；P59 与训练图属于同一图族。

- 选组冻结：`data/original_labels/r6/holdout_selection.json`，SHA-256 `53c7f7f9ada188f34b1854ea5fac741891eb6d7e5dbab357b441b072ba1a240d`
- 标签冻结：`data/original_labels/r6/holdout_freeze.json`，SHA-256 `11ed7e4c178832bd9ac11d745f06eb960d90a76472e3a3f00a96cbc27fba55e3`
- `python -m demo.r6_data verify` 会检查回执，并逐图核对留出图像和标签的哈希。

## 4. 去重

去重用 pHash（`catalog_real.perceptual_hash`），阈值 10 bit，比对对象包括 18 张 R5 父图、冻结页 P25/P26/P57/P59/P62，以及素材包内部，命中后再人工目视复核。
结果：没有跨组近重复，也没有与受保护页的近重复。与受保护页最近的几对是 kunyou2_p013–P25 16 bit、kunyou2_p012–P62 18、abb_p015_2–R5 p032 18、
tbbx_p003–R5 p047 18。包内 4–10 bit 的近对都属于同一组（同一模板的方案表），目视确认方案不同，保留。

## 5. 标注约定（沿用 gbt_core）

- 框住设备本体，不含外部引线；矩形框先粗标，再自动收紧到墨迹范围（`tight`）。剪引线模式（`trim`）会切掉斜置刀闸，所以默认不用。
- 避雷器、接地开关的框包含接地符号。多线图按单极标注（QF、FU）。三角形电容器组算一个电容器。同一线上上下叠放的两圈算一个 CT；三相横排的 CT 每圈各标一个。
- 电压互感器只在图中有 TV/PT 字样、型号、配置表或图例支持时才标（HEAG 的 JDZ 配置表、WANKONG 的 JDZX 配置表、LINMAI 和 HUAPU 的 TV 文字）。WANKONG 077 的 Δ/Y 双圈按配置表 SC9 标为变压器。
- 不标的元件：带电显示器、接触器 KM／VSC、插头触点、热继电器、软起动器、熔断器式开关、零序 CT、控制器、电阻、电缆头、表计。
- 拿不准的元件不标，列入本地 `data/original_labels/r6/pending_review.csv`（17 条）：主要是无文字的三绕组或双圈互感器、标有 TV 但画成单线圈的放电线圈、QSE 组合开关、零序 CT、过小的符号，以及 CN09 环网柜页。

## 6. 统计

| 类别 | R5 框（图族） | R6 新增训练框（图族） | 训练合计 | R6 内部留出框（图族） |
|---|---:|---:|---:|---:|
| 0 断路器 | 185 (13) | 69 (7) | 254 | 12 (1) |
| 1 隔离开关 | 221 (11) | 1 (1) | 222 | 4 (1) |
| 2 变压器 | 71 (11) | 5 (2) | 76 | 0 |
| 3 发电机 | 24 (7) | 0 | 24 | 0 |
| 4 接地开关 | 14 (5) | 18 (4) | 32 | 2 (1) |
| 5 避雷器 | 16 (4) | 41 (6) | 57 | 6 (1) |
| 6 熔断器 | 26 (4) | 58 (6) | 84 | 18 (2) |
| 7 电流互感器 | 13 (2) | 194 (7) | 207 | 3 (1) |
| 8 负荷开关 | 0 | 0 | 0 | 0 |
| 9 电动机 | 0 | 4 (2) | 4 | 3 (1) |
| 10 电压互感器 | 0 | 19 (4) | 19 | 7 (1) |
| 11 电抗器 | 0 | 16 (4) | 16 | 6 (1) |
| 12 电容器 | 0 | 42 (5) | 42 | 13 (1) |

R6 新增训练图 24 张、467 框；留出 5 张、74 框。R5 框数取自 gbt_core 标签文件（R5 的 review 中 9–12 类未写入标签）。
CT 新增数偏高，原因是三相横排每圈各标一个，而且集中在 LINMAI 和 TBB 两组。电动机只有 4 框，仍然不够。
`symbol_catalog.csv` 中 9–12 类保持 `train=no`（`training_names` 要求训练类为连续前缀，改动会破坏 R5 工具），只更新了 deferred_reason。是否把这几类开进训练，由 Worker T 用 R6 清单决定。

## 7. 给 Worker T 的清单

`data/original_labels/r6/manifest.json`（本地，gbt_core 格式，`schema_version` 1，`round` r6，`training_names` 列出全部 13 个目录类）。
每张图记录 `drawing_id, origin, source, source_file, source_sha256, url, page, family, split(train|holdout_internal), width, height, counts, note, image, labels, image_sha256, labels_sha256`。
同目录还有 `counts.json`（按 split 的类别框数与图族）、`source_groups.csv`、`dedup.json`、`annotations.json`（粗框规格），自检叠加图在 `runs/r6_data/overlays/`。
复现步骤：`python -m demo.r6_data render`、`groups`、`dedup`、`build`、`verify`。

未完成：TUP、CN03、CN06/CN07、CN08 以及 ABB/HEAG/MECAN/WANKONG 的其余候选图尚未标注（训练候选共 77 张，已标 24 张）。
