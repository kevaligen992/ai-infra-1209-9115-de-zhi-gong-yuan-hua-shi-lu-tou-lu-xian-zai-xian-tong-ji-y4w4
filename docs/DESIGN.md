# 地质公园化石露头路线精排与岩层打散及落石重排引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- 工程定位：纯 Python 3.11 标准库实现的地质研学露头路线多阶段精排后端，通过 SQLite WAL 持久化策略版本与防篡改排单日志，将数值校准精排、分布外（OOD）安全拒识、雨后落石半开窗过滤与岩层滑动打散串联为确定性链路。
- 目标场景：地质公园研学领队、地质课程教师与园区安全调度员，在给定团队人数、学段安全等级、目标化石层位与考察时刻后，生成岩层时代均衡、零落石封控违规的露头研学行程单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `geologist_pref_prep` | 团队规模、学段限制与化石层位解析校验 | `CLI rank` / `POST /api/v1/geopark/expeditions/rank` | `src/geopark_fossil_rank/geologist_pref_prep/service.py` | `tests/test_geologist_pref_prep.py` |
| `stratum_welford_norm` | 地层倾角、湿度、海拔、碎石度 Welford 单趟标准化 | `GeoparkRankingPipeline.rank_expedition` | `src/geopark_fossil_rank/stratum_welford_norm/service.py` | `tests/test_stratum_welford_norm.py` |
| `outcrop_match_ranker` | 平移 Softmax 精排、Helmholtz 自由能拒识与批不变性评分 | `POST /api/v1/geopark/expeditions/rank` | `src/geopark_fossil_rank/outcrop_match_ranker/service.py` | `tests/test_outcrop_match_ranker.py` |
| `litho_div_mix` | 滑动窗口岩层/年代反连排打散与最大余额配额分配 | `GeoparkRankingPipeline.rank_expedition` | `src/geopark_fossil_rank/litho_div_mix/service.py` | `tests/test_litho_div_mix.py` |
| `rockfall_win_rerank` | UTC 半开区间雨后落石封控窗剔除与脏封控隔离 | `POST /api/v1/geopark/expeditions/rank` | `src/geopark_fossil_rank/rockfall_win_rerank/service.py` | `tests/test_rockfall_win_rerank.py` |
| `geopark_policy_vault` | WAL 乐观锁策略发布/回滚与 `config_hash` 缓存失效广播 | `CLI policy-publish` / `POST /api/v1/geopark/policy/publish` | `src/geopark_fossil_rank/geopark_policy_vault/service.py` | `tests/test_geopark_policy_vault.py` |
| `fossil_rank_journal` | SHA-256 哈希链研学排单日志、链校验与原子 JSON 导出 | `CLI journal-export` / `POST /api/v1/geopark/journal/export` | `src/geopark_fossil_rank/fossil_rank_journal/service.py` | `tests/test_fossil_rank_journal.py` |
| `stratum_ranking_eval` | 离线 NDCG@k、MRR、岩性 ILD、校准误差 ECE 与封控零违规评估 | `CLI eval` / `POST /api/v1/geopark/eval/run` | `src/geopark_fossil_rank/stratum_ranking_eval/service.py` | `tests/test_stratum_ranking_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 极端地形偏移与零方差特征 | `E[x^2]-E[x]^2` 负方差或常数列除零产生 `NaN` | Welford 单趟在线归约并将 `eps` 置于 `sqrt(var + eps)` 内部 | `src/geopark_fossil_rank/stratum_welford_norm/service.py` | `tests/test_stratum_welford_norm.py::TestStratumWelfordNormalizer::test_high_offset_and_zero_variance_stability` |
| 极端 Logits 与 OOD 未知露头 | `exp(x)` 溢出 `Inf` 或未校准 OOD 样本高置信误放行 | 最大值平移 LogSumExp/Softmax 结合 Helmholtz 自由能与特征范数联合拒识 | `src/geopark_fossil_rank/outcrop_match_ranker/service.py` | `tests/test_outcrop_match_ranker.py::TestOutcropMatchRanker::test_extreme_logits_match_decimal_oracle` |
| 单条与混长短批次推理差异 | 跨样本统计或补齐占位污染导致同露头打分漂移 | 推理阶段严格隔离补齐项并锁定单样本前向计算路径 | `src/geopark_fossil_rank/outcrop_match_ranker/service.py` | `tests/test_outcrop_match_ranker.py::TestOutcropMatchRanker::test_batch_invariance_single_vs_padded_batch` |
| 岩性配额非整除与连续同岩层 | 四舍五入导致总站点数不守恒或连续页岩单调排布 | 最大余额法保证整数槽位守恒并叠加滑动窗口防连排约束 | `src/geopark_fossil_rank/litho_div_mix/service.py` | `tests/test_litho_div_mix.py::TestLithoDivMixer::test_largest_remainder_quota_conservation` |
| 雨后落石封控边界与脏时区记录 | 封控起止端点归属错判、偏移时区错位或脏区间静默放行 | 统一归约至 UTC 半开区间 `[start, end)`，格式/倒置记录进隔离区并保守拦截 | `src/geopark_fossil_rank/rockfall_win_rerank/service.py` | `tests/test_rockfall_win_rerank.py::TestRockfallWinReranker::test_half_open_boundary_and_adjacent_windows` |
| 策略并发发布与下游陈旧缓存 | 旧版本静默覆盖新策略或换版后仍命中旧缓存结果 | SQLite `BEGIN IMMEDIATE` 校验 `expected_version` 并向三大下游广播 `config_hash` 失效 | `src/geopark_fossil_rank/geopark_policy_vault/service.py` | `tests/test_geopark_policy_vault.py::TestGeoparkPolicyVault::test_optimistic_lock_and_invalidation_broadcast` |
| 日志篡改与持久化路径不可写 | 排单记录被静默改写、导出半截文件或只读路径启动失败 | SHA-256 链式摘要核验、`mkstemp+fsync+os.replace` 原子导出及不可写路径内存降级 | `src/geopark_fossil_rank/fossil_rank_journal/service.py` | `tests/test_end_to_end.py::TestEndToEndPipeline::test_unwritable_db_path_falls_back_cleanly` |

## 4. 核心一致性与工程不变式
- **配置指纹与缓存一致性**：策略每次发布或回滚生成确定性 SHA-256 `config_hash`，在提交事务后同步向 `outcrop_match_ranker`、`rockfall_win_rerank` 与 `fossil_rank_journal` 推送失效通知，杜绝旧策略缓存复用。
- **配额守恒与封控零违规不变式**：任意 `top_k` 下最大余额配额总和恒等于可分配槽位数；任何命中 `[closure_start_utc, closure_end_utc)` 或损坏待查封控记录的露头不得进入终排单。
- **批不变性与哈希链不可抵赖**：单条请求与混合批请求针对同一露头得分绝对误差 `< 1e-9`；所有排单结果均链式写入 SQLite WAL 日志并可经确定性重放校验完整性。

## 5. 当前范围与运行边界
- 全程仅依赖 Python 3.11 标准库运行，不依赖第三方机器学习框架、外网权重或远程天气接口。
- 当前版本针对单园区离线种子库与批量 JSON/HTTP 请求设计，不包含实时遥感雷达流接入与 Web 图形界面。
