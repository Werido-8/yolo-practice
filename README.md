# 电气一次接线图 YOLO 最小 Demo

本地 Python 流程从 PDF 原图或页面区域提取设备框、导线、候选端口和线网，输出 JSON 和三张叠加／拓扑图。所有 PDF、标注、训练和推理均保留在本机。当前交付有可复现的 CPU 权重及同源整图运行产物，厂内最终图已登记并封存。

## 本机环境

Windows 11，Python 3.12.13，PyTorch 2.9.1+cpu，TorchVision 0.24.1+cpu，Ultralytics 8.3.240，OpenCV 4.12.0.88，PyMuPDF 1.26.7，NumPy 2.2.6。使用 8 核 16 线程 Intel CPU，PyTorch 训练线程设为 6。CUDA 不可用。隔离环境位于 `.venv`。

在项目根目录打开 PowerShell。已有环境和权重可直接从「复现整图推理」开始。

Git 仓库包含代码、可复现步骤和训练记录。PDF、含来源登记的数据清单、生成图像和权重保存在本地。新克隆需要把获准使用的原始汇总 PDF 放到 `DOCS/` 下的原文件名位置，才能复现本文的教材训练。文档中指向 `runs/` 和 `outputs/` 的链接对应本地生成的文件。

```powershell
uv venv --python 3.12.13 .venv
uv pip install --python .venv/Scripts/python.exe --index https://download.pytorch.org/whl/cpu torch==2.9.1+cpu torchvision==0.24.1+cpu
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
$env:PYTHONIOENCODING = 'utf-8'
$env:MPLBACKEND = 'Agg'
```

## 数据和训练

`data/manifest.csv` 以 PDF 物理页和原始图族记录来源、用途、哈希及许可范围。训练使用用户提供的汇总 PDF P23、P32、P40、P44、P47 的原始嵌入图片。P57 留作同源内部验证。每个页面里的多个子图保留在同一集合。五份标准分别为 22、36、71、103、43 页，汇总 PDF 为 102 页。标准及汇总 PDF 的图例页仅用于核对符号，P67～102 未用于训练。

| 用途 | 原图页 | 切片 | 断路器 | 隔离开关 | 变压器 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 5 | 31 | 42 | 101 | 10 |
| 同源内部验证 | 1 | 4 | 5 | 8 | 4 |

类别计数来自原图框。标注由执行代理在原生像素图上目视整理，供开发使用，未经过独立人工复核。类别与边界见 `data/symbol_catalog.csv`，原图 YOLO 标签见 `data/original_labels/`，`data/tiles.jsonl` 记录切片到原图及 PDF 的变换。重叠切片共享同一母图。

`weights/yolo11n.pt` 是 Ultralytics 官方 YOLO11n 的通用预训练权重，训练数据由其发布方提供。当前未独立审计通用预训练语料的潜在重叠。初始权重 SHA-256 为 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`。[Ultralytics 发布资产](https://github.com/ultralytics/assets/releases/tag/v8.3.0)

```powershell
# 仅在初始权重缺失时下载公开资产
if (-not (Test-Path weights/yolo11n.pt)) {
    New-Item -ItemType Directory -Force weights | Out-Null
    curl.exe -fL -o weights/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
}
if (-not (Test-Path data/manifest.csv)) {
    .venv/Scripts/python.exe -m demo.dataset freeze
}
.venv/Scripts/python.exe -m demo.dataset prepare
.venv/Scripts/python.exe -u -m demo.train --epochs 24 --threads 6 --name baseline_repro
```

`prepare` 校验原始 PDF 哈希并在所在机器生成 `data/data.yaml` 的绝对路径。实际运行使用 `--name baseline`，已保留该目录，复现使用新名称。实际权重位于 `runs/baseline/weights/best.pt`，日志、退出码、参数和训练时的清单快照分别在 `runs/baseline.log`、`runs/baseline.exit.txt`、`runs/baseline/{args.yaml,provenance.json,results.csv,manifest.csv}`。训练完成后才登记用户指定的最终测试文件，训练时快照与当前清单均已保留。

## 本地识别与复核

在项目根目录安装 `requirements.txt` 后启动服务，再打开 [本地复核页面](http://127.0.0.1:8000)。

```powershell
.venv/Scripts/python.exe -m demo.webui
```

页面可上传 PDF、PNG 和 JPG。PDF 使用物理页码，默认 200 DPI。页面默认选择「R6 · 实验」模型，
使用 `runs/core_classes_r6/device_profile.json` 和斜线、R6 拓扑选项；本机没有该配置时回退到五类基线。
五类基线 `runs/device_expansion/weights/best.pt` 识别断路器、隔离器、变压器、发电机和接地开关，仍可在页面选择，
命令行显式指定该权重即可复现页面结果。页面也可选择 CLI 默认的三类权重 `runs/baseline/weights/best.pt`；
命令行默认权重不变。R6 页面结果可用下面第二条命令复现。
本机存在 `runs/core_classes_r7/device_profile.json` 时，页面会多出「R7 · 实验」可选项（默认仍为 R6）。
R7 新增负荷开关、电动机、接触器三个实验类，数据与评估见 `training/13-r7-data.md`、`training/13-r7-training.md`。
封存图纸（最终测试、external_val、Test-B、Test-S2）上传时会被拒绝，提示中写明命中的封存角色。
Plant P1 通过页面上的专用入口打开，普通上传仍执行封存检查。

```powershell
.venv/Scripts/python.exe -m demo.infer development --pdf drawing.pdf --page 57 --dpi 200 --weights runs/device_expansion/weights/best.pt --output outputs/webui_parity
.venv/Scripts/python.exe -m demo.infer development --pdf drawing.pdf --page 57 --dpi 200 --device-profile runs/core_classes_r6/device_profile.json --slanted --r6-topology --output outputs/webui_parity_r6
```

框的确认、改类、删除、新增和撤销可保存至本机 `webui_data/`。页面可导出原始拓扑 JSON、
当前可见图层的 SVG 叠加图，以及已保存的 YOLO 标签。模型识别统计来自原始分析，人工改类和补框在核对类别中统计。
YOLO 标签使用标签类别表的目录编号，支持导出模型类别以外的人工标注。拓扑仍对应原始分析。
批量导出需要新目录。清单保留来源组已登记的划分，未登记时按组分配。Plant P1 复核记录带有说明并仅进入留出集。

```powershell
.venv/Scripts/python.exe -m demo.webui export --output webui_data/export_reviewed
```

在页面批量确认时，可按类别和最低置信度保存对应的复核动作。导出复核包会把已保存的图像、YOLO 标签、逐条操作记录和分类统计写入 `webui_data/exports/`。

```powershell
$package = .venv/Scripts/python.exe -m demo.webui export-package
.venv/Scripts/python.exe -m demo.webui merge --package $package --output webui_data/next_round
```

合并命令默认读取核心类别和 R6 整图清单，也可重复传入 `--base` 指定其他清单。它生成下一轮整图清单与标签，并按来源组分开存放训练集和开发留出集。训练图族进入训练集，厂站 P1 只进入开发留出集，封存测试图纸仍被拒绝；已登记的评估页即使所属图族有训练页，也只进入开发留出集。只有复核完成（无剩余待确认框）的页面才进入合并结果并替换同一页的原始标注，未完成的记录列入清单的 `held_reviews`，同一页不会重复放入。本地清单缺少封存测试集登记时，上传、导出和合并都会拒绝继续。导出时无法读取的复核记录会被跳过，并在返回结果和 `stats.json` 的 `skipped` 中列出。清单记录每张复核图的进度和无法确认的实例数；“无法确认”框仅保留在复核包和统计中。该命令只生成数据。

学习记录从本机 R5、R6 训练产物读取。后续训练可在 `runs/review_rounds/` 按轮次写入 JSON 记录，包含 `round`、`used_review_revisions`（实际使用的复核 ID 到版本号）、`instances`（逐类真实训练整图实例数）和 `holdout`（留出集到逐类 `tp`、`fp`、`fn`）。合并清单提供候选版本号，训练记录只填实际使用的版本。

命令行也支持直接分析 PNG 和 JPG。

```powershell
.venv/Scripts/python.exe -m demo.infer development --image drawing.png --weights runs/device_expansion/weights/best.pt --output outputs/image_review
```

## 复现整图推理

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m demo.infer development --drawing p057 --output outputs/repro_p057
$pdf = (Get-ChildItem -LiteralPath DOCS -Filter '*YOLO训练用.pdf').FullName
.venv/Scripts/python.exe -m demo.infer development --pdf $pdf --page 57 --clip 244.63 217.63 475.38 519 --output outputs/repro_p057_pdf
```

`--clip` 接受旋转后的 PDF 页面坐标，顺序为左、上、右、下，单位为点。产物 `topology.json` 内的像素坐标以输出原图左上角为原点，`source.original_to_pdf_pt` 是转换到 PyMuPDF 未旋转页面坐标的六参数仿射矩阵，顺序为 `[a,b,c,d,e,f]`。PDF 页面可提取足够轴向矢量笔画时优先使用矢量线路。含大幅嵌入图的页面采用栅格线路提取，并在结果里记录实际走的分支。

- `devices.png` 中 CB 为断路器、DS 为隔离开关、TR 为变压器，框上数字为检测置信度。
- `lines.png` 中蓝线为候选线路，橙圈为无法确定是否相连的交叉，绿点为候选连接点。
- `topology.png` 保留图纸空间布局，使用彩色线网呈现已关联端口，以灰线显示尚无设备端口的线路片段。实心端口表示有候选线网，空心端口表示当前未关联或有疑义。
- `topology.json` 中用 `connections[].evidence_line_id` 查端口对应笔画，再由 `nets[].line_ids` 和 `junction_ids` 追踪相关导线及接点。设备两个端口各自接入线网，供静态核查。

线路提取针对正交接线。斜线、弧形跨线、虚线、短线、歪斜扫描和文字干扰可能造成断开或误检。漏检设备也可能让符号笔画保留在线路结果中。未见明确圆点的四向交叉保留为疑义。四向圆点和母线依据图形证据生成候选，图纸中不同的可视约定仍需核对。输出仅表达静态接线候选，供人工逐条核对。

## 训练和试跑导线分割

导线模型学习可见的正交导线像素。使用教材 P32、P44、P47 的导线中心线标注与程序生成小图训练。P57 用于同源整图对照。端口、接点和线网关系使用几何规则生成。

```powershell
.venv/Scripts/python.exe -m demo.train_wires --name wire_repro --epochs 12
.venv/Scripts/python.exe -m demo.infer development --drawing p057 --wire-weights runs/wire_baseline/best.pt --output outputs/repro_p057_wire
```

训练复现产物在 `runs/wire_repro/`，已运行的权重在 `runs/wire_baseline/best.pt`。若使用复现权重，将命令里的路径改为 `runs/wire_repro/best.pt`。有线段模型权重时，栅格分支先按原规则找线段，再筛除模型证据不足的线段。JSON 保留筛除的段及支持比例，并额外输出 `wire_probability.png` 和 `wire_mask.png`。省略 `--wire-weights` 可得到同一张图的几何基线。矢量优先分支继续使用 PDF 的可见路径。

## 独立验证与最终测试

厂内图的文件名及 SHA-256 已写入清单。当前仅计算文件哈希，尚未读取 PDF 页面、渲染或推理。独立验证图到位后，在清单的 `external_val` 行记录图纸路径、图族、来源组、物理页、哈希和本地使用许可，核对独立来源和模板后，使用 `development --pdf` 得到验证报告。若独立人工标注者已提供正式测试金标，预测前另行记录其版本、摘要及评价范围，保持金标封存。

独立验证完成后，用固定的权重、页码、区域和阈值创建一次性配置，再执行最终测试。以下命令依赖已完成的独立验证报告，示例页码、DPI 和阈值由验证及独立审查确定。

```powershell
.venv/Scripts/python.exe -m demo.infer freeze-test --validation-report outputs/external_val/topology.json --page 1 --dpi 200 --conf 0.25
.venv/Scripts/python.exe -m demo.infer final
```

冻结配置保留实现与权重哈希以及运行参数，最终产物写入 `outputs/test_plant_actual_01/`。最终目录由程序以独占方式创建，防止重复运行覆盖已锁定结果。缺少独立人工金标时，最终演示只作定性观察。

## 试跑扩展版权重

五类设备模型增加了发电机（GEN）和接地开关（ES）。扩展导线模型可在栅格掩膜中识别更多走线形态，拓扑仍按轴向线段构建。两份权重均可单独指定。

```powershell
.venv/Scripts/python.exe -m demo.infer development --drawing p059 --weights runs/device_expansion/weights/best.pt --wire-weights runs/wire_expansion/best.pt --output outputs/repro_expansion_p059
```

实际执行摘要及可追踪的示例见 [RESULTS.md](RESULTS.md)。训练记录包含输入与划分、参数、评价范围、误差观察和复现入口。[01 设备检测](training/01-device-yolo11n.md) · [02 导线分割](training/02-wire-segmentation.md) · [03 局部线路关系](training/03-line-relations.md) · [04 导线场景扩展](training/04-wire-scenarios.md) · [05 设备类别扩展](training/05-device-expansion.md)
