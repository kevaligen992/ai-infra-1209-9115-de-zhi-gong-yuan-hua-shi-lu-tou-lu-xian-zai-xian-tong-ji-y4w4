> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 地质公园化石露头路线精排与岩层打散及落石重排引擎 (`geopark_fossil_rank`)

面向地质研学领队的纯 Python 3.11 标准库路线精排、岩性层位均衡打散与雨后落石半开窗排除后端引擎（CLI + `ThreadingHTTPServer` JSON API）。

## 核心功能模块

1. `geologist_pref_prep`：解析研学团队人数、年龄段限制、目标化石层位（如寒武纪三叶虫页岩、侏罗纪灰岩）与安全坡度上限。
2. `stratum_welford_norm`：基于 Welford 单趟在线归约的地层倾角、崖壁含水率、步道海拔与碎石松动度标准化，具备高偏移稳定性与零方差防除零保护。
3. `outcrop_match_ranker`：平移 LogSumExp / Softmax 数值稳定精排、温度缩放与 Helmholtz 自由能分布外（OOD）拒识，严格保证单条与混合批次推理一致（Batch Invariance），并按 `config_hash` 缓存。
4. `litho_div_mix`：滑动窗口岩性与地质年代防连排打散，结合最大余额法（Largest Remainder）保证岩性配额整数守恒。
5. `rockfall_win_rerank`：基于 UTC 半开区间 `[closure_start_utc, closure_end_utc)` 执行雨后落石与碎石滑坡封控窗剔除，并按 `config_hash` 缓存。
6. `geopark_policy_vault`：基于 SQLite WAL `BEGIN IMMEDIATE` 与 `expected_version` 乐观锁实现策略发布与回滚，变更后向精排器、落石重排器与日志库广播 `config_hash` 失效。
7. `fossil_rank_journal`：SHA-256 哈希链防篡改研学排单日志、链完整性校验与原子化 JSON 导出（临时文件 + `fsync` + `os.replace`）。
8. `stratum_ranking_eval`：离线评估 `NDCG@k`、`MRR`、岩性内部多样性（ILD）、最大连续岩性长度、落石零违规率与校准误差（ECE）。

## 快速运行

### 运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 运行 CLI 演示与评测

```bash
PYTHONPATH=src python3 -m geopark_fossil_rank.cli demo
PYTHONPATH=src python3 -m geopark_fossil_rank.cli eval --bench sample_data/stratum_eval_bench.json
```

### 启动 HTTP JSON 服务

```bash
PYTHONPATH=src python3 -m geopark_fossil_rank.server --host 0.0.0.0 --port 8000
```

或使用 Docker Compose 启动（宿主机映射端口 `22115`）：

```bash
docker compose up --build -d
curl -s http://127.0.0.1:22115/healthz
```
