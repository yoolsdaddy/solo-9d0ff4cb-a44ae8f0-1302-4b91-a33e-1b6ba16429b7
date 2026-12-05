# 共享权重检查点验证 Demo

Flask + NumPy 的小型演示：词嵌入 `embed` 与输出层 `head` 共享同一份权重
（`head == embed.T`），另有一块初值数值相同、但完全独立的权重 `bias`。

## 运行

```bash
docker compose up --build
# 打开 http://localhost:5000
```

本地（不依赖 Docker，Python ≥ 3.10）：

```bash
python -m pip install -r requirements.txt
DATA_DIR=/tmp/shared-weight-demo FLASK_SECRET_KEY=dev \
  gunicorn --bind 0.0.0.0:5000 --workers 1 --threads 4 app.wsgi:app
```

测试：

```bash
python -m pytest -q tests/test_app.py
```

## 模型与梯度

- 前向：`h = x @ embed + x @ bias`，`logits = h @ head`（`head = embed.T`）。
- 6 条固定 one-hot 样本、固定目标 `(id+1) % V`、全批量交叉熵、SGD lr=0.5。
- 共享权重只更新一次：`embed ← embed − lr·(g_embed + g_headᵀ)`，
  随后 `head ← embed.T`（不再单独更新 `head`）。
- 独立权重照常：`bias ← bias − lr·g_bias`。
- 已用中心差分核对：合并梯度与 bias 梯度相对全批量均值损失的最大误差约 5e-9。

## 检查点

| 格式 | 内容 | 大小（第 0 步 / 第 2 步） |
|---|---|---|
| 全量 NPZ | `embed`、`head`、`bias` 三个数组，旧脚本可逐数组读取 | 1224 B / 1224 B |
| 共享权重 NPZ | `tied_weights`（唯一共享数组）、`__binding__`（JSON）、`bias` | 828 B / 1062 B |

- 共享版用 `np.savez_compressed` 写出，避免 ZIP 条目开销抵消省下的数组；
  理论上省去一份 `embed.npy`（288 B）加上压缩收益。
- 加载共享版：以 `tied_weights` 为唯一事实来源派生 `embed` 与 `head`，
  两者不可能互相矛盾；缺 `bias` 时保留当前模型的独立权重。
- 加载全量版：数组中缺少、形状不符，或 `embed.T` 与 `head` 不相等
  （容差 1e-7）时**拒绝加载并保留当前模型**，页面给出最大绝对差与原因。

## 页面功能

- 训练 1 步、重置、导出两种格式、下载 NPZ、上传 NPZ。
- 展示检查点大小与每个数组的字节数。
- “导出 → 加载 → 续训对比”：从同一文件加载后训练 2 步，与不中断连续训练
  2 步（同一组样例梯度）比较，逐数组显示最大绝对差、共享绑定复检、
  独立权重与共享权重的偏离、梯度范数。
- 导出后若又训练过，对比会显示“检查点与当前模型不同步”及漂移量。

## 实测

- `pytest -q tests/test_app.py`：14 passed。
- 第 0 步导出后立即对比：全量与共享版两步后差异均为 0（逐位一致）。
- 导出后继续训练 2 步再对比：两步后最大差异约 0.50（页面会明确标注不同步）。
- 上传 `head` 与 `embed.T` 相差 9 的 NPZ：加载被拒绝，提示“已保留当前模型”，
  通过前后会话状态比对确认 `embed`/`bias` 未变化。

## 未完成 / 限制

- 未实际执行 `docker compose up`：当前环境没有 Docker CLI/守护进程，无法构建镜像；
  Dockerfile 与 compose 文件仅做静态审查与 YAML 解析，服务改用本地 gunicorn
  （与容器相同的 `app.wsgi:app` 入口与 1 worker/4 线程参数）实测。
- 状态存为单容器本地 JSON（`/data`），gunicorn 固定 1 worker；不做多副本共享。
- 小规模教学 demo，无鉴权、无 CSRF token，仅适合本地使用。
