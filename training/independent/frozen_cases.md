# 独立冻结候选接点案例（阶段 A）

- 冻结时间（本机）: 2026-12-22T14:55:02+09:00
- 案例数: 40（真实教材 27 + 程序合成 13）
- 封存厂内最终测试图: **未打开/渲染/推理**（仅使用 manifest 中 6 张教材页的内嵌图）。
- 文件: `frozen_cases.json`（权威）、`frozen_cases.md`、`build_frozen.py`/`probe.py`（生成与量测脚本）、`frozen_cases.sha256`。

## 来源分布

| 来源 | 案例数 | 标注类型 | manifest 划分 |
|---|---|---|---|
| p023 (thermal_plant_main) | 5 | 代理标注 | train |
| p032 (single_bus) | 4 | 代理标注 | train |
| p040 (breaker_and_half) | 6 | 代理标注 | train |
| p044 (unit_connection) | 3 | 代理标注 | train |
| p047 (bridge_connection) | 4 | 代理标注 | train |
| p057 (auxiliary_supply) | 5 | 代理标注 | internal_val |
| 合成（13 个模板，种子 2026122201–13） | 13 | 合成 | 不适用 |

真值分布: connected=27, uncertain=4, not_connected=9。
接点类型: t_junction=16, bend=7, unmarked_crossing=6, dashed_linkage=1, marked_crossing=4, explicit_crossover=1, gap_break=1, cross_device_guard=2, port_near_no_connection=1, near_parallel_no_contact=1。

## 独立性与使用限制（重要）

1. 所有真实案例来自实现者已用于训练/内部验证的同一批 6 张教材图。**只有 p057（5 例，R18–R22）是 manifest 中的 internal_val**；其余 22 例所在页在 manifest 中为 train，只能当作开发版同源检查，**不得**作为独立泛化证据；若实现者要评测这些案例，须把对应整页/整原图族从训练集中剔除（按图族留一）。
2. 标注者是代理（我），通过目视教材图并用像素臂长量测（`probe.py`）校验几何；不是行业人员。
3. 合成案例仅用于确定性/保护逻辑检查，不得称业务泛化。
4. R25/R26（p023 无点穿越=不连接）依据同图选择性使用圆点的约定，属中等置信；p040/p057 全图无点，相同形态一律 uncertain（R07/R08/R19）。
5. 真值语义: `connected` 两线在中心点电气相连；`not_connected` 明确不连；`uncertain` 无明确约定，模型应弃权/保持 uncertain，**不得**计为误连或正确连接。
6. 坐标: 真实案例为该页内嵌原图的原生像素(`doc.extract_image(xref)`，xref 见 manifest)；中心点已吸附到局部墨迹，`arm_lengths_px` 为中心向四向连续墨迹长度(上限 40/合成 60)。合成案例图由 `build_frozen.py` 按种子确定性重绘（200×200，PNG 哈希已记录）。

## 案例表

| id | 来源 | 中心(px) | 类型 | 真值 | 短引线 | 依据 |
|---|---|---|---|---|---|---|
| R01 | p032 | [286, 87] | t_junction | connected |  | WL1 vertical meets earthing-switch horizontal; no dot, T geometry |
| R02 | p032 | [93, 88] | bend | connected |  | horizontal from QE top bar turns down at its end |
| R03 | p032 | [818, 411] | t_junction | connected |  | WL3 column lands on busbar W |
| R04 | p032 | [432, 413] | t_junction | connected | 是 | 28 px lead from busbar W down to QS1 top bar |
| R05 | p040 | [252, 157] | t_junction | connected |  | WL1 riser reaches busbar W2 beneath the disconnector |
| R06 | p040 | [252, 405] | bend | connected |  | riser turns left to the QS31/QS22 junction |
| R07 | p040 | [248, 878] | unmarked_crossing | uncertain |  | G1 lead passes busbar W1; no dot, drawing uses no dots anywhere |
| R08 | p040 | [625, 878] | unmarked_crossing | uncertain |  | G3 lead passes busbar W1; no dot, no crossing convention |
| R09 | p040 | [625, 401] | bend | connected |  | G3 lead turns into QS-column junction |
| R10 | p040 | [744, 640] | bend | connected |  | WL3 riser turns left into the QS21 junction |
| R11 | p044 | [580, 308] | bend | connected |  | transformer tertiary lead turns up to QS31 |
| R12 | p044 | [48, 17] | t_junction | connected |  | busbar tap down to QS22 |
| R13 | p044 | [393, 17] | t_junction | connected | 是 | short stub from busbar to QS22 top bar |
| R14 | p047 | [742, 273] | t_junction | connected | 是 | 23 px lead from column to QF3 end bar |
| R15 | p047 | [1042, 273] | t_junction | connected | 是 | 27 px lead from column to QF3 end bar |
| R16 | p047 | [105, 358] | t_junction | connected | 是 | 40 px lead from column to QF3 end bar |
| R17 | p047 | [890, 480] | dashed_linkage | not_connected |  | dashed mechanical linkage QS1-QS2 is not a conductor |
| R18 | p057 | [95, 368] | t_junction | connected |  | vertical taps upper busbar |
| R19 | p057 | [95, 398] | unmarked_crossing | uncertain |  | same vertical passes lower busbar; no dot, no convention |
| R20 | p057 | [149, 282] | t_junction | connected |  | riser meets horizontal joining two disconnectors |
| R21 | p057 | [480, 282] | t_junction | connected | 是 | 32 px lead from transformer column to isolator bar |
| R22 | p057 | [607, 283] | bend | connected |  | horizontal turns down to breaker |
| R23 | p023 | [53, 229] | marked_crossing | connected |  | filled dot on W5 where column crosses; dot convention used on this drawing |
| R24 | p023 | [97, 254] | marked_crossing | connected |  | filled dot on W4 |
| R25 | p023 | [53, 254] | unmarked_crossing | not_connected |  | same column crosses W4 with no dot while neighbours use dots deliberately; dot-convention reading (drawing marks intended joins with dots); confidence medium |
| R26 | p023 | [97, 229] | unmarked_crossing | not_connected |  | column crosses W5 with no dot; dot convention evident; dot-convention reading (drawing marks intended joins with dots); confidence medium |
| R27 | p023 | [253, 609] | marked_crossing | connected |  | filled dot at 10 kV bus W3 |
| S01 | syn:t#2026122201 | [99, 94] | t_junction | connected |  | T by construction |
| S02 | syn:bend#2026122202 | [106, 105] | bend | connected |  | L corner by construction |
| S03 | syn:dot4#2026122203 | [101, 98] | marked_crossing | connected |  | filled dot on four-way crossing |
| S04 | syn:plain_cross#2026122204 | [106, 102] | unmarked_crossing | uncertain |  | plain crossing, no convention declared |
| S05 | syn:hop#2026122205 | [106, 94] | explicit_crossover | not_connected |  | hop arc = explicit cross-over, by construction |
| S06 | syn:gap#2026122206 | [95, 106] | gap_break | not_connected |  | stub stops short of the bus with a visible gap |
| S07 | syn:short_lead_dev#2026122207 | [97, 94] | t_junction | connected | 是 | 12 px lead bus->device box |
| S08 | syn:adjacent_boxes#2026122208 | [98, 101] | cross_device_guard | not_connected |  | two device boxes 10 px apart; wires only on outer sides; no edge across the pair |
| S09 | syn:near_miss_box#2026122209 | [102, 97] | port_near_no_connection | not_connected |  | line ends 26 px short of device face; no port edge |
| S10 | syn:through_box#2026122210 | [105, 103] | cross_device_guard | not_connected |  | collinear wires on both sides of one box must not merge nets through the device |
| S11 | syn:thick_bus#2026122211 | [100, 104] | t_junction | connected |  | stub off a 7 px bus |
| S12 | syn:dot_t#2026122212 | [104, 97] | t_junction | connected |  | dotted T |
| S13 | syn:parallel#2026122213 | [97, 94] | near_parallel_no_contact | not_connected |  | two lines 9 px apart, never touch |
