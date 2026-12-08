# 地质公园化石露头路线精排引擎 规格契约文档 (`SPEC.md`)

## 1. 数据契约与核心结构

### 1.1 领队查询与标准化特征
- **学段安全上限 (`AgeTier`)**：
  - `elementary`：最大地层倾角 `28.0°`，最大碎石指数 `0.25`，单组建议人数 `≤ 35`。
  - `middle_school`：最大地层倾角 `35.0°`，最大碎石指数 `0.35`，单组建议人数 `≤ 45`。
  - `university`：最大地层倾角 `48.0°`，最大碎石指数 `0.55`，单组建议人数 `≤ 50`。
  - `research`：最大地层倾角 `65.0°`，最大碎石指数 `0.75`，单组建议人数 `≤ 25`。
- **地形特征向量 (`TERRAIN_FEATURE_KEYS`)**：按固定顺序 `(slope_dip_deg, cliff_moisture_pct, trail_elevation_m, scree_index)` 组织，所有数值须为有限 `float`。

### 1.2 策略快照与配置指纹 (`config_hash`)
- 将去除易变 `version` 字段后的策略字典按 `json.dumps(..., sort_keys=True, separators=(",", ":"))` 规范化序列化后计算 SHA-256 十六进制摘要。
- 下游精排缓存、落石窗口缓存与排单日志均绑定该 `config_hash`。

## 2. 核心数学公式与数值容限

### 2.1 Welford 单趟在线标准化
对特征 $x_1, \dots, x_n$ 执行单趟递推：
$$\mu_k = \mu_{k-1} + \frac{x_k - \mu_{k-1}}{k}, \quad M_{2,k} = M_{2,k-1} + (x_k - \mu_{k-1})(x_k - \mu_k)$$
$$\sigma_{\varepsilon} = \sqrt{\max(0, M_{2,n} / n) + \varepsilon}, \quad z = \mathrm{clip}\left(\frac{x - \mu_n}{\sigma_\varepsilon}, -8.0, 8.0\right)$$
其中默认 $\varepsilon = 10^{-8}$。在均值达 $10^5$ 叠加微小扰动或全常数零方差列下，标准差下界受 $\sqrt{\varepsilon}$ 保护，不出现 `NaN` 或除零异常。

### 2.2 平移 LogSumExp / Softmax 与 Helmholtz 自由能
对非补齐候选露头 logits $z \in \mathbb{R}^C$ 与温度 $T > 0$：
$$\mathrm{LSE}(z/T) = m + \ln \sum_{i=1}^C \exp\left(\frac{z_i}{T} - m\right), \quad m = \max_i \frac{z_i}{T}$$
$$p_i = \frac{\exp(z_i/T - m)}{\sum_{j=1}^C \exp(z_j/T - m)}$$
- **精度容限**：在极端输入（包含 $\pm 500$ 量级）下，相对 50 位 `Decimal` 高精度参考基线的最大绝对误差 `< 1e-6`。
- **Helmholtz 自由能 OOD 拒识**：
  $$E(x; T) = -T \cdot \mathrm{LSE}(z/T) + 1.25 \cdot \max(0, \|z_{\mathrm{terrain}}\|_2 - L_{\mathrm{norm}})$$
  当 $E(x; T) > \tau_{\mathrm{ood}}$ 时触发 `helmholtz_energy_ood_rejected` 拒识。
- **批不变性**：单样本推理与含补齐占位项的混合批推理针对同一有效露头的得分误差严格 `< 1e-9`。

### 2.3 最大余额配额与滑动打散
给定总站点数 $K$ 与各岩性权重 $w_c$，先计算基础整数槽位 $b_c = \lfloor K \cdot \tilde{w}_c \rfloor$，再按余数 $K \cdot \tilde{w}_c - b_c$ 降序分配剩余 $K - \sum_c b_c$ 个槽位，保证 $\sum_c q_c = K$ 精确守恒。

### 2.4 雨后落石半开区间与离线指标
- 所有封控区间统一转换为 UTC `datetime`，按半开区间 $[t_{\mathrm{start}}, t_{\mathrm{end}} + \Delta_{\mathrm{buf}})$ 判定：满足 $t_{\mathrm{start}} \le t_{\mathrm{inspect}} < t_{\mathrm{end}} + \Delta_{\mathrm{buf}}$ 时剔除，右端点 $t_{\mathrm{end}} + \Delta_{\mathrm{buf}}$ 开放放行。
- 离线指标包括 `NDCG@k`（空相关集返回 `0.0` 并计数）、`MRR`、岩性内部多样性 `ILD`、`Max Lithology Streak`、`Closure Exclusion Rate` 与校准误差 `ECE`。

## 3. 退化状态码与错误映射
| 原因码 / 错误类 | HTTP 状态 | 触发条件 | 处理语义 |
|---|---:|---|---|
| `MALFORMED_CANDIDATE` | 200 (单条隔离) | 候选露头缺字段或非有限数值 | 剔除该露头并记录原因 |
| `CAPACITY_EXCEEDED` | 200 (单条隔离) | `group_size > max_group_capacity` | 严格容量过滤时拦截 |
| `helmholtz_energy_ood_rejected` | 200 (OOD 拒识) | 自由能高于 `ood_energy_threshold` | 进入 `ood_rejected` 队列 |
| `MALFORMED_TIMESTAMP` / `INVERTED_OR_EMPTY_INTERVAL` | 200 (隔离) | 封控时间戳非法或 `end <= start` | 隔离并触发 `corrupt_closure_fail_safe` |
| `POLICY_VERSION_CONFLICT` | 409 | `expected_version != active_version` | 拒绝陈旧提交，保持原策略不变 |
| `JOURNAL_TAMPER_DETECTED` | 422 | SHA-256 哈希链断链或摘要不匹配 | 拒绝导出并标出篡改序号 |
