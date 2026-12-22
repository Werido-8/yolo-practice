# 06 · 斜线拓扑

实现环境为 Windows CPU、Python 3.12.13、OpenCV 4.12.0、PyMuPDF 1.26.7、PyTorch 2.9.1+cpu、Ultralytics 8.3.240。执行模型为 Codex `gpt-6.2-sol`，推理档 `high`。

## 可追踪的候选连接

`--slanted` 启用斜线拓扑。教材原生图在切除设备框及边缘留量后，用霍夫和 LSD 产生候选，再以窄条内逐步可达的 8 邻域墨迹追踪确认。PDF 矢量模式使用连续实线中的直线子路径，并通过原图到 PDF 的逆仿射变换定位到输出像素。矢量候选同样要求可见墨迹。设备遮罩内的笔画不参与线网合并。

两段候选只有在其接触处存在局部连续墨迹时才进入接点判断。斜线端点需要可沿另一端继续追踪至已有导线或设备框边界。设备端口需要端点切向与唯一设备边相交、接触处有连续原始墨迹，并通过其他设备遮挡检查。同一设备面的多个候选保持疑义。无点交叉不合并，明确间隙、虚线和自由端刀臂不能凭端点距离补齐。短斜段、贴近方位轴的斜段、部分被框遮盖的线及有噪声的曲线仍可能漏检或产生孤立候选。

`lines[].evidence.type` 保存 `ink` 或 `vector`，矢量记录 PDF 路径和子路径下标。斜线接点和端口关联记录接触像素及证据类型。加载导线权重时，斜线另记 `model_probability` 支持比例。该分数只作为辅证，路径与接点均由图形证据构建。`slanted_evidence.png` 使用蓝色显示墨迹线段、紫色显示矢量线段、绿色显示候选接触、橙色显示疑义。省略 `--slanted` 恢复既有正交拓扑。

## P59 同图对照

使用教材原生嵌入图和相同五类权重，置信度 0.25，未加载可选导线或局部关系权重。教材 SHA-256 为 `73f7a98c361b71423d4af86629117f8a43fabbc0221ad991e3768291bfb4255d`，权重 SHA-256 为 `954ed5e133550dc5a334f74c72861993ea671dad8a74e3a989b3502869ef79c6`。

```powershell
.venv/Scripts/python.exe -m demo.infer development --drawing p059 --weights runs/device_expansion/weights/best.pt --output outputs/r4_slanted_p059_base
.venv/Scripts/python.exe -m demo.infer development --drawing p059 --weights runs/device_expansion/weights/best.pt --slanted --output outputs/r4_slanted_p059_final
.venv/Scripts/python.exe -m demo.slanted_eval outputs/r4_slanted_p059_base outputs/r4_slanted_p059_final
```

三条命令退出码均为 0。两个拓扑 JSON 的 SHA-256 依次为 `2782b398c9a16aaeba2a33c73f32d95f61d2b0cdc10e668afbbc8105ada76e1f` 和 `091ea20085839062e7775bea925c53f7bdaef78adac62e8e6bac5865b7d1562a`。输出与日志留在本机 `outputs/r4_slanted_*`。

| 指标 | 正交 | 启用斜线 |
| --- | ---: | ---: |
| 设备框 | 37 | 37 |
| 总线段 | 314 | 322 |
| 斜线候选 | 0 | 8 |
| 总接点记录 | 195 | 203 |
| 线网／连通分量 | 178 | 181 |
| 端口关联 | 18 | 21 |

从八条既有目视标注的 6 px 带内取实际墨迹，共 1,421 个参考像素。预测斜线 6 px 带覆盖其中 908 个（63.9%）。以覆盖单条参考墨迹的 30% 为命中门槛，命中 7/8 条。按既有标注顺序，逐段覆盖为 `120/169`、`120/178`、`158/179`、`129/170`、`116/182`、`0/166`、`138/195`、`127/182`。斜线分支和上轮模型的像素阈值各有不同定义，因此此处只比较拓扑坐标对相同参考像素的覆盖。

逐个核对八个馈线向外的斜转直折点，5 个产生正确候选连接、2 个保留疑义、1 个未生成，候选折点误连 0/5。四条新端口关联可追踪到变压器可见馈线，其中 `d1_bottom → a6 → j201 → l246` 是 P59 左图启动／备用变压器右侧馈线。`a1` 已与竖线合网，其变压器侧与已有轴向线争用 `d1_left`，使该端口从候选变为疑义。右图左侧厂用变压器的右馈线全部漏检，旧五类断路器误检 `d33` 的遮罩覆盖该斜段。第八条候选 `a8` 实际是左图启动／备用变压器圆弧上的切线片段，其交叉为疑义，未合入馈线。孤立候选也计为独立线网，连通改进以逐个核对的新增接点和端口为依据。上述计数只覆盖教材 P59。设备 P25 留出的使用范围见 [设备类别记录](07-device-classes.md)。

## 六类可选权重

```powershell
.venv/Scripts/python.exe -m demo.infer development --drawing p027 --device-profile demo/device_classes_config.json --output outputs/r4_slanted_profile_p027
.venv/Scripts/python.exe -m demo.infer development --drawing p059 --device-profile demo/device_classes_config.json --slanted --output outputs/r4_slanted_combined_p059
```

两条命令退出码均为 0。配置校验权重 SHA-256、连续类别 ID 及模型中的完整类别顺序，前五个 ID 沿用旧映射。设备叠图支持 ID 5 的 `SA` 标签。六类配置的权重 SHA-256 为 `360d19084a917903dcb10c5780eba2f215c1b21823bd110324c527feb58c7271`。普通开发入口继续使用三类基线，用 `--weights runs/device_expansion/weights/best.pt` 可显式恢复五类对照。P57 默认入口复跑与原拓扑 JSON 字节一致，SHA-256 为 `99246f76631e8f37db7feb6a5cf7e2c972ddce9514a484e481a9c083ec71e05e`。

## 测试与定性入口

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

复核修订后，全部 31 项测试通过，退出码为 0，P57 默认输出仍与原 JSON 字节一致。新增回归验证了复核摘要与结论检查、运行前拒绝被改写的复核文件、报告写入失败时保留推理原始错误、开发入口在计算哈希前拒绝封存路径及其硬链接，以及仅含斜向路径的矢量模式标记。定性入口用临时清单及合成 PDF 测试成功产物、源摘要变化失败、失败日志与退出码、重复运行拒绝。冻结时只读清单中的源摘要，唯一一次执行时核对输入字节。

冻结物理 P1 全页须提供已核阅的独立复核文件及其 SHA-256。程序核对原始文件字节，要求结论各包含一条 `Blocker: 0` 和 `Major: 0`，将摘要写入冻结记录并回显，执行前再次核验。发布版独立记录见 [R4 独立复核](independent/r4-verification.md)。不同换行格式的文件字节可能产生不同摘要。正式 `freeze-test` 仍要求独立 `external_val`。定性运行只记录模型预测和人工核对示例。

```powershell
$review = 'training/independent/r4-verification.md'
$reviewSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $review).Hash.ToLowerInvariant()
.venv/Scripts/python.exe -m demo.qualitative_run freeze --development-baseline outputs/r4_slanted_p059_base/topology.json --development-selected outputs/r4_slanted_p059_final/topology.json --independent-review $review --independent-review-sha256 $reviewSha --weights runs/device_expansion/weights/best.pt --slanted --page 1 --dpi 200 --conf 0.25 --line-mode auto
.venv/Scripts/python.exe -m demo.qualitative_run run
```

冻结文件在本机 `runs/qualitative_plant_p1.json`。运行只接受本地清单指定并冻结的 `external_test`，以独占方式创建 `outputs/qualitative_plant_p1`。目录保存冻结设置、日志、退出码、可生成的叠图和拓扑、带待核对项的本地报告。执行前先比对清单及其源路径与锁，再创建输出目录。目录存在时拒绝再次执行，推理内的源摘要校验失败也保留本次记录。

访问时间核查采用代码和复核命令追踪。`dataset.rows()` 只读 CSV，数据准备仅打开教材，复核所用的 `development --drawing` 只对所选教材 PDF 读字节并渲染。旧 `development --pdf` 会先计算显式参数文件的哈希，再与清单中的 `external_test` 摘要比较，因此显式传入封存路径曾可触发一次仅哈希读取。此次复核命令未使用该路径，没有证据把访问时间变化归因到具体进程。修订后，开发入口会在读字节前拒绝已知封存路径和同文件别名，保留对另存副本的摘要拦截。
