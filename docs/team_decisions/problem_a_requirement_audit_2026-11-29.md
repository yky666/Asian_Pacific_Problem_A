# 2026 APMCM A 题逐条核验｜2026-11-29

依据竞赛原包中的英文题面《2026 APMCM Problem A.pdf》（5 页，SHA-256 为 e76027c50e49bd656dad99ff50556fa374f11c6f8687c27fae2d526979c9586f）。各题依据为 A1 第 3 页、A2 第 3–4 页、A3–A4 第 4 页、A5 与建议信第 4–5 页。题面允许除 A1 外自行取得模型训练与验证所需的影像和参考数据。设施、道路、人口和假设需按证据范围引用。

| 小问 | 题面要求及已核实的交付 | 证据边界 |
|---|---|---|
| A1 已覆盖 | 附件三元组预处理、CNN/RF/Lee、独立样本像元识别、逐片新增面积误差和相对误差、空间重叠及分地表 FP/FN。614/136/164 空间划分，2 km 跨集缓冲，无跨集空间相交和光学/SAR 像元整片重复。主 CNN 留出 IoU 0.534、MAE 0.064 km²、总面积相对偏差 +9.91%，关键因素见波段 4 和特征/采样量对照。 | 标签 1 是官方参考，永久水体排除规则未有制作方确认。第 4 波段光谱身份仍未确认，实验使用归档 DN。地表误差分析是附件内光学判读样区。 |
| A2 已覆盖 | 难例及匹配漏报比较、多源融合与预训练对照，以面积 MAE 与 IoU 共同评估。固定架构划分下，公开预训练使面积 MAE 0.07286→0.06229 km²，IoU 0.46355→0.48293；同一留出集历史水体误报 4.67%→6.73%。四级新增面积/占比判级、无洪水单列和阈值不确定性已给出。 | 正式验证折无极强参考样本，另有训练池地域外推对照，不能写成完整四级独立验证。横州未用于训练、调参或选模型。 |
| A3 交付齐，迁移验证有限 | 冻结 A2 P1 在同一光学支持上分别应用于两景 7 月 7 日 SAR；扩展区域有灾前存量水、严格/中间/较宽新增、净增、占比及地图，显式标出未知区。 | P1 双景筛除灾前水后，仅有 0.1884 km² 共同新增，和同支持的中间雷达情景 4.5482 km² 差异大。雷达三情景承担前后水体收支和主 A4/A5 输入。7 月 7 日同景公开 GF3B 属独立处理而非独立采集，7 月 6 日 LT-1B 日期不同；没有可作 7 月 7 日像元级真值的同时间独立掩膜。 |
| A4 已有综合评估，设施空间项仍部分缺测 | 1 km 网格和尺度对照、三套 A3 掩膜、人口和道路暴露、等级与优先级图、P1 同域传递敏感性。新增独立面积项及 A2 四级强度代理的敏感性，与原前十分别重合 10/9/9 格。 | 暴露人口是 WorldPop 支持区估计。公开资料证实部分医院/安置点身份及校椅一中接收 156 人；尚无逐设施入口、洪灾时可用容量和同时间通行的充分空间证据，故设施不作为数值容量入分。建筑和地形是按需项，目前量化基础设施以道路为主。 |
| A5 与函件已覆盖 | 选定应急物资调度，明确 7 月 7 日 18:50、500 份、需求、路网、目标、约束和 A3/A4 到 A5 的直接接口。已比较不同路网、分仓及单点故障，保留逐格分配与路径。英文建议信包含监测、更新、调度及启用条件。 | 结果为压力情景，不是 18:50 实况指令。第三点容量与实际路段通行仍需核实。X474 单段重开列为反事实核查，与正常压力调度分开。 |

## 归档入口

- A1：paper/q1_verified.tex，runs/a1_raster_reaudit_v1/summary.json，runs/a1_band4_comparison_v1/summary.json。
- A2：runs/a2_geoid_pipeline_v1/paired_comparison.json，runs/a2_ai_research_v1/frozen_before_candidate_test.json。
- A3：runs/a3_hengzhou_water_balance_v1/p1_crosscheck.json，runs/a3_hengzhou_expanded_v1/coverage.json，runs/a3_a4_hengzhou_evidence_v1/summary.json。
- A4：runs/a4_a5_hengzhou_expanded_v1/a4_grids_1000m.csv，runs/a4_core_indicator_audit_v1/summary.json，docs/source_notes/a4_a5_facilities_roads_2026-11-28.md。
- A5 与函件：runs/a5_expanded_third_backup_v3/summary.json，runs/a5_expanded_third_backup_v3/central_B_diagnostics.csv，paper/recommendation_letter.tex。

数值链核验入口为 src/quality_checks/audit_submission_chain.py，已核过原模型身份与三套遥感至分配的衔接、93 个库存情景和 6,603 条网格记录。本轮附加核验覆盖 A4 的追加指标与 A5 的 24 组调度。学术披露和签字须由参赛队员根据自身工作据实确认。
