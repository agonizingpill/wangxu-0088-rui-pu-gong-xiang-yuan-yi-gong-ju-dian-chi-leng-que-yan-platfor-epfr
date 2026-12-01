# 锐谱 · 共享园艺工具电池冷却验台

薄荷社区的工具馆有一位库管与三名验台志愿者。过去靠 `薄荷机具归还试台.csv` 同时记未加载冷却、充放凭证和工具接口。不同代工具插口容易混领，刚归还热件的最新实读经常没有随同台账。锐谱关联合成机具和台架试段，以实际记录审核借出。

## 启动

```bash
cp .env.example .env
docker compose up -d --build --wait
docker compose exec -T backend python -m scripts.seed_demo
curl -fsS http://localhost:18667/health
```

网关、API 与数据库端口 18667/19667/18167。FastAPI、Python worker、PostgreSQL、Redis 和 Nginx 五服务，`/openapi.json` 可见接口。安装依赖后可在 backend 配置 `PROJECT_ID`、`DATABASE_URL`、`REDIS_URL`、`JWT_SECRET`，启动 `uvicorn main:app` 和 `python -m core.queue_worker`。源码在 domain，约束在 migrations。seed 有两个接口工具、一个电池和 126 条模拟温降参考。MIT License。

库管 `admin / admin-wangxu-demo` 维护接口实物和独立签借；验台员 `operator / operator-wangxu-demo` 写充放凭证、无载温度；观察员 `viewer / viewer-wangxu-demo` 读履历。通过 `/auth/login` 获取 JWT Bearer。

## 试台流程

1. 09:00 核对电池 `PACK-MINT` 和工具 `TOOL-MINT` 的 `PORT-NEW`。
2. 09:05 登互异的充电与放电回执，标出末次卸载时间。
3. 09:15 记录相对卸下时间的实际测点，仍处于台架最短冷却期时不借出。
4. 09:35 对无载试段调用样条回归获取预测同类温降范围。
5. 09:45 有测点超出本台架阈的较早曲线保留证据，不能签贷。
6. 10:00 重录实际分段后收最新末点，并拒绝用旧型机具装接。
7. 10:15 独立库管核台架、接口、温度、充放回执，并签与当期记录同码的借出单。

拟合把温升按起始差归一，时间用二次样条映射，与环境和初始差一起标准化后以 Elastic Net 回归。区间用参考拟合残差绝对值 P90 构造，保留源摘要。阶段由装载凭证和当前休止测点构成，签单再核对实际温度轨迹、配置阈和接口，不允许早期历史替换最新实测。

## 冷却模型换版

参考样本以**整条曲线**（`curve_code`，每条含从 0 分钟起的有序测点）管理，散点不能参与换版。

1. `GET /reference-curves` 查看现有整条曲线；`POST /reference-curves` 登记新曲线。
2. `POST /cooling-models/calibrations` 提交一组**现用模型没用过**的训练曲线，异步排队校准。系统自动把"两边都没用过"的整条曲线留作共同留出集；不足两条整条曲线时拒绝受理。
3. 校准在留出集上同时给候选与现用模型打分，只有**末点平均绝对误差不升、区间覆盖率不降**两条门槛都满足才启用；任一不达标则记为 `rejected`，现用模型保持不变。训练本身失败记为 `failed`，可用 `POST /cooling-models/{id}/retry` 按原样本重提，期间温降任务照常计算。
4. 两人同时提交时，每条校准以提交时刻的现用版本为基线并独立判定。后提交的批次先算完启用后，先提交的批次即使更晚算完也只能 `rejected`，盖不过已启用的新批（事务咨询锁 + 单一 active 部分唯一索引保证）。
5. 模型工件（样条节点、标准化参数、回归系数、残差 P90）以 JSON 持久化，预测按工件复现，无需重训。
6. 温降范围任务在**排队那一刻**钉住 `model_id`；排队期间换版，开算仍用排队时的版本。`GET /rest-sweeps/{code}/range` 返回 `model_version`，`GET /jobs/{id}` 的 `payload` 带所用 `model_id`，借出凭证证据也记录模型版本，可逐条核对。

`GET /cooling-models` 列出全部版本与门槛指标，`GET /cooling-models/active` 查看当前启用版本。仅 operator/admin 可登记曲线与提交校准，viewer 只读。
