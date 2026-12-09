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

**锁定基线（Locked Baseline）不变式**：引擎启动时以种子露头库拟合并冻结 Welford 统计量（`lock_baseline`）。此后所有单查、混合批与并发请求一律复用冻结的均值/方差/eps，禁止按请求批次重新 `fit`/`partial_fit`/`merge`（触发 `StratumNormError`）。因此同一露头的绝对 z 分数在任意批次组成下逐位一致。高吞吐场景使用 `transform_compact` 返回定序浮点元组行（`CompactStandardizedRow`），数学等价而内存占用显著降低。

**海拔平移不变特征**：海拔绝对 z 会随整体高程基准平移而改变，故海拔舒适度改用锁定基线的经验百分位秩
$$r(x) = \frac{\#\{x_i^{\text{base}} \le x\}}{n_{\text{base}}} - \tfrac{1}{2} \in (-\tfrac{1}{2}, \tfrac{1}{2}]$$
它仅依赖相对排序，对任意整体加性偏移严格不变，且与请求批次组成无关。

### 2.2 平移 LogSumExp / Softmax 与 Helmholtz 自由能
对非补齐候选露头 logits $z \in \mathbb{R}^C$ 与温度 $T > 0$：
$$\mathrm{LSE}(z/T) = m + \ln \sum_{i=1}^C \exp\left(\frac{z_i}{T} - m\right), \quad m = \max_i \frac{z_i}{T}$$
$$p_i = \frac{\exp(z_i/T - m)}{\sum_{j=1}^C \exp(z_j/T - m)}$$
- **精度容限**：在极端输入（包含 $\pm 500$ 量级）下，相对 50 位 `Decimal` 高精度参考基线的最大绝对误差 `< 1e-6`。
- **Helmholtz 自由能 OOD 拒识**：
  $$E(x; T) = -T \cdot \mathrm{LSE}(z/T) + 1.25 \cdot \max(0, \|z_{\mathrm{terrain}}\|_2 - L_{\mathrm{norm}})$$
  当 $E(x; T) > \tau_{\mathrm{ood}}$ 时触发 `helmholtz_energy_ood_rejected` 拒识。地形范数 $\|z_{\mathrm{terrain}}\|_2$ 仅纳入坡度、含水率、碎石度三个对整体高程基准平移不变的轴，显式排除海拔轴，使风险判定在大偏移后保持稳定。
- **批不变性**：单样本推理与含补齐占位项的混合批推理针对同一有效露头的得分误差严格 `< 1e-9`；在锁定基线下，单查、任意分批与并发工作线程对同一露头给出逐位一致的绝对得分。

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
| `SLOPE_RED_LINE_EXCEEDED` | 200 (准入硬拒) | 量纲归一后的坡度严格高于学段红线 | 在评分前剔除，任何软罚不得救回 |
| `RECON_RECORD_REVOKED` | 200 (准入硬拒) | 踏勘记录状态为撤回/作废（含晚到撤回） | 该记录不得再被待签单采信 |
| `RECON_SIGNATURE_PENDING` | 200 (准入硬拒) | 踏勘记录未完成会签（待签/未签/草签） | 无准入效力，评分前剔除 |
| `BORROWED_VALLEY_READING` | 200 (准入硬拒) | 测量溯源指向邻谷或测量谷与露头谷不一致 | 拒绝借用读数，防止掩盖本谷坡险 |
| `UNSUPPORTED_MEASUREMENT_UNIT` | 200 (准入硬拒) | 坡度/含水率/海拔单位标签无法识别 | 拒绝并隔离，禁止猜测性换算 |
| `MALFORMED_ADMISSION_RECORD` | 200 (准入硬拒) | 准入遥测缺字段或含非有限数值 | 拒绝并隔离 |

### 3.1 露头准入闸（硬规则，先于评分）
- **量纲归一契约**：坡度支持度/弧度（`degree`/`radian`），含水率支持百分比/单位区间小数（`percent`/`fraction`），海拔支持米/英尺（`metre`/`foot`）。所有输入先归一到规范单位（度、%、米），物理等价的不同单位表达必须产生完全相同的判定与得分。
- **记录生命周期**：撤回（`revoked/withdrawn/...`）与待签（`pending/unsigned/...`）状态一票否决；晚到的撤回同样使先前可采信的记录立即失效。
- **溯源一致性**：`data_provenance` 标记借用/外部，或 `measurement_valley_id ≠ outcrop_valley_id` 时拒绝，深谷页岩等本谷测量缺失须补测而非借邻谷读数。
- **坡度红线**：归一后坡度 `>` 学段 `max_slope_dip_deg` 即硬拒（恰好等于红线放行）。其余未触红线者由系统按评分/OOD/落石链路裁定，并在 `admission_clearances.release_basis` 中逐条说明放行依据。
