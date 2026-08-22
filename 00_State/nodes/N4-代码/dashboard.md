# N4 代码/代码迭代 · 节点首页

- 状态: **awaiting_local_verification**（R1 代码修复完成，待本地验证）
- 最近更新: 2026-08-22 04:59:49
- 本节点 goal: **R1: 修复 5 个 notebook 的 P0/P1 bug 并建立基线**

## 迭代记录

| 轮次 | 目标 | 状态 | 评分 | 决策 |
|---|---|---|---|---|
| R1 | 修 P0-1(doc未定义)/P0-2(ADF lags)/P0-3(fillna污染) + P1-1/P1-2/P2-1 | completed(待验证) | BLOCKED-静态自查通过 | pass_continue(条件性) |

## R1 修复清单

| ID | 位置 | 根因 | 修复方案 |
|---|---|---|---|
| P0-1 | main1.3 cell[3] | `doc` 从未实例化 → NameError | 补 `doc = Document()`；单品列改动态选择 |
| P0-2 | main1.2 cell[2][3] | ADF 默认 `lags=1` 非 AIC；死代码；命名错误 | 显式 `lags=None, method='aic'`；输出 trend 对比；改注释 |
| P0-3 | main1.1→1.3/1.4/1.5 | `fillna(0)` 污染相关性/正态检验 | 1.1 保留 NaN 导出；下游按有效记录过滤列 |
| P1-1 | main1.5 cell[2] | 硬编码 `columns[1:253]` | `select_dtypes` + 有效记录过滤 |
| P1-2 | main1.4 cell[2][3] | drop(columns[0]) 不稳；250 列热力图不可读 | `select_dtypes`；annot=False |
| P2-1 | main1.1 cell[8] | 变量名 top20_sales 实取前10 | 改名 top10_sales |

## 审阅记录

- R1 审阅: **未执行独立审阅（单宿主降级）**，本节点为执行方自查，如实声明 platform_mode=manual。
  - 待办: 用户本地跑通后，应由 mm-code-reviewer 独立复审 + 评分。

## 门禁状态

- P2（代码可运行）: **BLOCKED-待验证**（沙箱无 Python/依赖/数据，需用户本地运行）
- A1（反模式扫描）: pending（本地验证后补扫）

## 运行验证要求（用户本地）

```bash
# 需 Python 3.9+，安装依赖
pip install pandas numpy matplotlib seaborn scipy openpyxl python-docx arch
# 按 1.1→1.5 顺序运行，附件1-4.xlsx 放在同级目录，确保 ./results/ 存在
```

## R2 迭代记录（三题）

| 题 | 产物 | 验证结果 | 评分 |
|---|---|---|---|
| 问题一 | 5/5 notebook + p1_kpss.py | 本地跑通；KPSS 交叉验证（月4/6平稳一致、日5/6季节成分） | 7.4 |
| 问题二 | build_p2_data.py + p2_predict.py | 销量/批发价与原结果 corr=1.0000；定价 corr=0.9967（覆盖117/186 vs 原49/245） | 7.5 |
| 问题三 | p3_optimize.py（多场景） | 场景0 复现原 Solver 1532.29；场景2 改进 1407.34（+6.2%） | 7.6 |

- 决策：pass_continue（综合 7.5）
- 门禁：P2 = PASS（本地运行验证）；S1-N4 = PASS；S2-N4 = PASS
