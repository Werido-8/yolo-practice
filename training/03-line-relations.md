# 03 · 局部线路关系

开发推理通过 --relation-weights 显式启用模型。省略此选项时，P57 的设备、端口、线段、接点、线网、端口连接和冲突与前轮保存的几何 JSON 逐项相同。

## 候选、输入与数据

候选来自设备遮罩切开的轴向笔画。T 形、折点和带点交叉要求中心与笔画之间存在连续墨迹。无点四向交叉始终弃权。断开候选要求贯穿笔画的两侧有对齐短桩和可见间隙，部分弧形跨线满足该条件。短笔画的恢复要求与已有垂直方向的长笔画直接接触。启用导线分割时也须通过其支持阈值。只有预测为连接且有连续证据的接点参与合并。端口沿已有笔画关联，设备框距离本身不产生边。

两尺度 17×17 墨迹采样输入 24 隐层单元的两层全连接网络，含 13,921 个参数。connected_probability 是未经校准的 sigmoid 输出，明确决定要求预测方向分数至少 0.70。无点四向交叉跳过打分。truth 和 annotation 只随评测标签输出，未知真值不参与拟合。

- 拟合使用教材 P32 单母线族、P44 单元接线族的代理目视标注和 orthogonal_local 合成模板。有效样本为教材 41 例、合成 86 例，合计 78 正、49 负。未使用人工金标。
- 整页及图族留出 P57 厂用电接线族。实现者评了 25 个代理目视标注点，另评 compact_rotated 留出合成模板 36 例。种子和分组见 [冻结配置](03-line-relations-split.json)。
- 审查员冻结的 40 例在训练完成后评分。P57 开发标签与审查员 R18–R22 五例全部重合。R18、R19 的坐标一致，R20、R21、R22 对应同一接点，坐标各相差 1 像素。P57 虽整页留出拟合，仍来自同一教材汇总，且两套评测重复使用这些位置。P57 的两组结果均属同源开发检查。
- 其余 22 个真实案例来自同一汇总文档，其中 7 例来自拟合图族，15 例来自其它图族。审查员的 13 个合成案例使用不同模板和种子 2026122201–2026122213，结果只代表所覆盖图形的运行表现。厂内最终图未打开、渲染或推理。对于业务泛化，未获得独立证据。[审查员核验记录](independent/verification.md)

## 对照结果

两种方法使用同一候选清单，以原图像素的切比雪夫距离 ≤2 唯一配对。缺少或歧义匹配计弃权。几何对原有正向候选采用原判定，对双侧间隙判断开，对新增短线候选及无点交叉保留疑义。结构保护另检查整个线网和端口，结果计入审查员合成行。正确只统计已知真值。误连为负例被连上，漏连为正例被明确判断开，弃权为已知真值未形成明确判断。正例弃权也造成实际未连通。未知列为保持疑义数/未知真值数。

| 分组 | 总数（正 / 负 / 未知） | 方法 | 正确 | 误连 | 漏连 | 弃权 | 未知保持 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 实现者开发 P57 | 25（15 / 8 / 2） | 几何 / 学习 | 15 / 17 | 2 / 4 | 0 / 0 | 6 / 2 | 2/2 |
| 实现者留出合成 | 36（24 / 6 / 6） | 几何 / 学习 | 22 / 14 | 0 / 0 | 0 / 4 | 8 / 12 | 6/6 |
| 审查员训练图族 | 7（7 / 0 / 0） | 几何 / 学习 | 7 / 7 | 0 / 0 | 0 / 0 | 0 / 0 | — |
| 审查员同文档其它图族 | 15（10 / 3 / 2） | 几何 / 学习 | 8 / 7 | 0 / 0 | 0 / 0 | 5 / 6 | 2/2 |
| 审查员 P57 同源留出页 | 5（4 / 0 / 1） | 几何 / 学习 | 4 / 3 | 0 / 0 | 0 / 0 | 0 / 1 | 1/1 |
| 审查员合成 | 13（6 / 6 / 1） | 几何 / 学习 | 7 / 6 | 0 / 0 | 0 / 0 | 5 / 6 | 1/1 |

R25、R26 依据图纸圆点惯例由代理判为断开，标注置信度中等。两种方法均弃权。审查员合成跨线 S05 判为断开。单侧间隙 S06 无候选，两者均弃权。冻结集的结构保护仅有 4 例，两种方法均通过。其中 2 例检查遮罩两侧端口分属不同线网，另 2 例检查近设备未接端口和平行线无连接。这些结果覆盖所列场景，反映两种方法共用的几何保护。

### T 形、折点与带点四向交叉的弃权

冻结标签中有 23 个 T 形或折点，全部为连接正例。几何弃权 4/23（17.4%），学习弃权 7/23（30.4%）。以下列出任一方法弃权的全部案例。

| 案例 | 真值形态 | 几何 | 学习 | 弃权原因 |
| --- | --- | --- | --- | --- |
| S02 | 合成折点 | 连接 | 弃权 | 学习接通分数 0.540779，处于弃权区间。 |
| S11 | 合成粗母线 T 形 | 弃权 | 弃权 | 几何将局部笔画归为无点四向交叉，模型跳过打分。 |
| S12 | 合成带点 T 形 | 弃权 | 弃权 | 几何将局部笔画归为无点四向交叉，模型跳过打分。 |
| R05 | P40 母线 T 形 | 弃权 | 弃权 | 匹配点被归为无点四向交叉，模型跳过打分。 |
| R15 | P47 短引线 T 形 | 连接 | 弃权 | 学习接通分数 0.493342，处于弃权区间。 |
| R22 | P57 折点 | 连接 | 弃权 | 学习接通分数 0.568650，处于弃权区间。 |
| S07 | 合成设备短引线 T 形 | 弃权 | 弃权 | 设备遮罩切分后的笔画提取未形成可匹配的短引线接点。 |

带点四向交叉依赖几何圆点检测。R23（P23 真实圆点）和 S03（合成实心圆点）均未通过该检测，被归为无点交叉。模型对这两例从未打分或作出连接判定，几何和学习均弃权。R24、R27 等先被几何识别为带点交叉的候选才进入学习评分。几何圆点检测漏检后，模型无法补判，这是已知覆盖局限。

审查员 7 个正例被标记为短引线，几何正确 6/7，学习正确 5/7。单元测试用固定正向模型验证另一个 7 像素的短引线可以恢复。在真实 P57 YOLO 推理中，短引线 l23 从 (50,472) 到 (50,482)，可从 r12（(50,481)，分数 0.997601）追到 j12、n6、端口 d15_bottom 和 d6_top。

P57 (466,541) 处，参考设备框对照的 r20 把发电机上缘弧线认成折点，将 l8 与恢复的 s9 合并，分数 0.893062。几何对照对同一候选弃权，这是学习模型新增的误连。训练集仅有 127 个有效样本，教材部分来自两页，模型有过拟合风险。0.70 是实验阈值，模型分数未校准。几何对照继续作为默认，学习模型保持不启用。

## 运行记录

起始分支 main，HEAD 62bae21，工作树干净。已有 .venv 使用 Python 3.12.13、PyTorch 2.9.1+cpu、OpenCV 4.12.0.88、NumPy 2.2.6、PyMuPDF 1.26.7 和 Ultralytics 8.3.240。CPU 单线程，CUDA 不可用，种子 491，12 轮，batch 16，AdamW（学习率 0.003，默认权重衰减 0.01），BCE，固定末轮。拟合 0.167 秒，BCE 从 0.647833 降至 0.035635。[逐轮 CSV](03-line-relations-epochs.csv)

~~~powershell
.venv/Scripts/python.exe -u -m demo.train_relations --name line_relations
.venv/Scripts/python.exe -m demo.infer development --drawing p057 --output outputs/line_relations_p057_geometry
.venv/Scripts/python.exe -m demo.infer development --drawing p057 --relation-weights runs/line_relations/final.pt --output outputs/line_relations_p057
.venv/Scripts/python.exe -m unittest discover -s tests -v
~~~

训练、两次推理、测试和冻结评测均退出 0，13 项测试通过。复现时使用新输出目录名。日志及退出码位于 runs/line_relations*.log 和 runs/line_relations*.exit.txt。冻结评测的 `$scratch` 需要存放审查员的合成图。可按下列命令从仓库内的生成器重建，冻结案例文件仍使用版本库中的原件。

~~~powershell
$scratch = 'runs/line_relations_review_inputs'
@'
from pathlib import Path
from shutil import copy2
import subprocess
import sys

import pymupdf
from demo.dataset import COMPILATION, PAGES

root = Path(sys.argv[1])
scripts = root / "generator"
scripts.mkdir(parents=True, exist_ok=True)
for filename in ("build_frozen.py", "probe.py"):
    copy2(Path("training/independent") / filename, scripts / filename)
with pymupdf.open(COMPILATION) as pdf:
    for page, (xref, _) in PAGES.items():
        image = pdf.extract_image(xref)
        (root / f'p{page:03}.{image["ext"]}').write_bytes(image["image"])
subprocess.run([sys.executable, str(scripts / "build_frozen.py"), str(root)], check=True)
'@ | .venv/Scripts/python.exe - $scratch
.venv/Scripts/python.exe -m demo.eval_frozen_relations --cases training/independent/frozen_cases.json --scratch $scratch --weights runs/line_relations/final.pt --output runs/line_relations_review_repro
~~~

`demo/train_relations.py` 在原始训练后修改了评测计数条件，以纳入结构保护检查。原始 `provenance.json` 如实记录训练时脚本的 SHA-256 `fd44ecb291bf0437f18113f1e753e93751997a1a376468daf23073939bc3591e`。提交 `9190cf9` 中脚本的 SHA-256 为 `69a50a1ce5827923c1f435f90bd5873de4289b93dcb9fa4e793a561e32b922fd`。审查员用提交版重跑，权重、候选与几何对照 JSON 的哈希一致，逐轮损失结果一致。

下表的 `results.csv` 和 `provenance.json` 哈希只用于核验原始产物。重跑时，前者的逐轮墙钟耗时会变化，后者记录的训练脚本摘要与原始版本不同，因此两份文件的原始哈希均无法按提交版重跑复现。

冻结审查文件按原字节提交。`.gitattributes` 对摘要登记的四个文件禁用换行转换，可在检出后直接校验 `independent/frozen_cases.sha256`。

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
