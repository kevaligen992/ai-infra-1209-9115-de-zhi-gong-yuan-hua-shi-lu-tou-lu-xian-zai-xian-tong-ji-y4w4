# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

## 准入与不变性验证子命令

```sh
# 10 万观测锁定基线压测（输出耗时、吞吐、峰值路径与 OOD 计数）
PYTHONPATH=src python3 -m geopark_fossil_rank.cli bench --observations 100000

# 量纲/海拔大偏移/批次组成不变性模糊测试，违规则退出码 1
PYTHONPATH=src python3 -m geopark_fossil_rank.cli fuzz --cases 300

# 撤回/待签/邻谷借用/越红线/坏单位对抗回放，违规则退出码 1
PYTHONPATH=src python3 -m geopark_fossil_rank.cli fault-replay --cases 200
```
