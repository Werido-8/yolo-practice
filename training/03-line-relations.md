# 03 · 局部线路关系

开发推理通过 --relation-weights 显式启用模型。省略此选项时，P57 的设备、端口、线段、接点、线网、端口连接和冲突与前轮保存的几何 JSON 逐项相同。

## 候选、输入与数据

候选来自设备遮罩切开的轴向笔画。T 形、折点和带点交叉要求中心与笔画之间存在连续墨迹。无点四向交叉始终弃权。断开候选要求贯穿笔画的两侧有对齐短桩和可见间隙，部分弧形跨线满足该条件。短笔画的恢复要求与已有垂直方向的长笔画直接接触。启用导线分割时也须通过其支持阈值。只有预测为连接且有连续证据的接点参与合并。端口沿已有笔画关联，设备框距离本身不产生边。

两尺度 17×17 墨迹采样输入 24 隐层单元的两层全连接网络，含 13,921 个参数。connected_probability 是未经校准的 sigmoid 输出，明确决定要求预测方向分数至少 0.70。无点四向交叉跳过打分。truth 和 annotation 只随评测标签输出，未知真值不参与拟合。

- 拟合使用教材 P32 单母线族、P44 单元接线族的代理目视标注和 orthogonal_local 合成模板。有效样本为教材 41 例、合成 86 例，合计 78 正、49 负。未使用人工金标。
- 整页及图族留出 P57 厂用电接线族。实现者评了 25 个代理目视标注点；另评 compact_rotated 留出合成模板 36 例。种子和分组见 [冻结配置](03-line-relations-split.json)。
- 审查员冻结的 40 例在训练完成后评分。P57 的 5 例由独立审查流程标注，和实现者评测同页，部分点位重合。其余 22 个真实案例来自同一汇总文档，其中 7 例来自拟合图族，15 例来自其它图族。审查员的 13 个合成案例使用独立模板和种子 2026122201–2026122213。合成结果仅代表所覆盖图形的运行表现。厂内最终图未打开、渲染或推理。

## 对照结果

两种方法使用同一候选清单，以原图像素的切比雪夫距离 ≤2 唯一配对。缺少或歧义匹配计弃权。几何对原有正向候选采用原判定，对双侧间隙判断开，对新增短线候选及无点交叉保留疑义。结构保护另检查整个线网和端口，结果计入审查员合成行。正确只统计已知真值。误连为负例被连上，漏连为正例被明确判断开，弃权为已知真值未形成明确判断。正例弃权也造成实际未连通。未知列为保持疑义数/未知真值数。

| 分组 | 总数（正 / 负 / 未知） | 方法 | 正确 | 误连 | 漏连 | 弃权 | 未知保持 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 实现者开发 P57 | 25（15 / 8 / 2） | 几何 / 学习 | 15 / 17 | 2 / 4 | 0 / 0 | 6 / 2 | 2/2 |
| 实现者留出合成 | 36（24 / 6 / 6） | 几何 / 学习 | 22 / 14 | 0 / 0 | 0 / 4 | 8 / 12 | 6/6 |
| 审查员训练图族 | 7（7 / 0 / 0） | 几何 / 学习 | 7 / 7 | 0 / 0 | 0 / 0 | 0 / 0 | — |
| 审查员同文档其它图族 | 15（10 / 3 / 2） | 几何 / 学习 | 8 / 7 | 0 / 0 | 0 / 0 | 5 / 6 | 2/2 |
| 审查员 P57 留出图族 | 5（4 / 0 / 1） | 几何 / 学习 | 4 / 3 | 0 / 0 | 0 / 0 | 0 / 1 | 1/1 |
| 审查员合成 | 13（6 / 6 / 1） | 几何 / 学习 | 7 / 6 | 0 / 0 | 0 / 0 | 5 / 6 | 1/1 |

R25、R26 依据图纸圆点惯例由代理判为断开，标注置信度中等。两种方法均弃权。审查员合成跨线 S05 判为断开；单侧间隙 S06 无候选，两者均弃权。结构保护两种方法均通过 4/4 例，其中 2 例检查遮罩两侧端口分属不同线网，另 2 例检查近设备未接端口和平行线无连接。

审查员 7 个正例被标记为短引线，几何正确 6/7，学习正确 5/7。P47 R15 的真实短引线接点约在 (1042,273)，模型分数 0.493342，弃权。带设备的合成短引线 S07 未形成候选，均弃权。单元测试用固定正向模型验证另一个 7 像素的短引线可以恢复。在真实 P57 YOLO 推理中，短引线 l23 从 (50,472) 到 (50,482)，可从 r12（(50,481)，分数 0.997601）追到 j12、n6、端口 d15_bottom 和 d6_top。

P57 (466,541) 处，参考设备框对照的 r20 把发电机上缘弧线认成折点，将 l8 与恢复的 s9 合并，分数 0.893062；同候选的几何对照弃权。这是新增误连。R22 的真实折点 (608,283) 已提取，学习分数 0.568650，弃权。当前结果不足以启用学习默认。

## 运行记录

起始分支 main，HEAD 62bae21，工作树干净。已有 .venv 使用 Python 3.12.13、PyTorch 2.9.1+cpu、OpenCV 4.12.0.88、NumPy 2.2.6、PyMuPDF 1.26.7 和 Ultralytics 8.3.240。CPU 单线程，CUDA 不可用，种子 491，12 轮，batch 16，AdamW（学习率 0.003，默认权重衰减 0.01），BCE，固定末轮。拟合 0.167 秒，BCE 从 0.647833 降至 0.035635。[逐轮 CSV](03-line-relations-epochs.csv)

~~~powershell
.venv/Scripts/python.exe -u -m demo.train_relations --name line_relations
.venv/Scripts/python.exe -m demo.infer development --drawing p057 --output outputs/line_relations_p057_geometry
.venv/Scripts/python.exe -m demo.infer development --drawing p057 --relation-weights runs/line_relations/final.pt --output outputs/line_relations_p057
.venv/Scripts/python.exe -m demo.eval_frozen_relations --cases training/independent/frozen_cases.json --scratch D:/Work/Orca-Runs/20261222-yolo-line-relations/indep_scratch --weights runs/line_relations/final.pt --output runs/line_relations/frozen
.venv/Scripts/python.exe -m unittest discover -s tests -v
~~~

五条命令均退出 0，13 项测试通过。复现时使用新输出目录名。日志及退出码位于 runs/line_relations*.log 和 runs/line_relations*.exit.txt。训练时代码和输入摘要见 runs/line_relations/provenance.json。冻结评测增加了对结构保护检查的计数入口，原拟合与开发计数逻辑相同。

| 文件 | SHA-256 |
| --- | --- |
| runs/line_relations/final.pt | 79a2077dca8d3e3f868ea61bad1b2b45f364ea02bd8830fd2f0113a0981c1114 |
| runs/line_relations/results.csv | 0ab4c51f1c6a3840dbaaff302d2463ded8d14b67f8165f3a9c775997b814bd2d |
| runs/line_relations/provenance.json | 673ad0084508b12a237b5510510f66190dd66885a94ada03f5e42d76adb3396f |
| runs/line_relations.log | 9f9128c17bfa5341a7c503141e570092ad886acec58e202463500a1de1490d57 |
| runs/line_relations/same_source-candidates.json | 1e9849bab20c37bd099bc16f638eb320408e17152a2032b30ec08035ecb8958c |
| runs/line_relations/same_source-geometry.json | d9b9703719e91df43597d30e4ed2d09666d1ea509d38a7b83550bb367d086602 |
| runs/line_relations/synthetic_held_out-candidates.json | 6c17420d4d017cd3d800c82c19d19fd3157a7df110aac045d3fdc21d4a548892 |
| runs/line_relations/synthetic_held_out-geometry.json | 5ab2f40305ce08d146b007482ad7f50e7dbb73c87ce16064ec4ea70be307d6b6 |
| training/independent/frozen_cases.json | 756dc5cf57c2bae40bc9260293226b0455936e24dcf4cebaa0a2937fd15b613f |
| runs/line_relations/frozen/candidates.json | fb238ef2f25237741b66abf3e9d84d845a47ae8871568474e6875afb782d725b |
| runs/line_relations/frozen/geometry.json | 71317cffd0bd5ea5225d12749c9eae56f7d4f84d12c6dc684ffefbd4abc77e09 |
| outputs/line_relations_p057/topology.json | 6a8dac9d388c2e148f7d7cbaae3ec0ae4fbdec8b48062a4638a52d025e89483d |
| outputs/line_relations_p057_geometry/topology.json | 99246f76631e8f37db7feb6a5cf7e2c972ddce9514a484e481a9c083ec71e05e |
