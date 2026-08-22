# Vegetable Pricing & Restocking Model

2023 年高教社杯全国大学生数学建模竞赛 C 题——蔬菜类商品的自动定价与补货决策。
本项目为算法迭代版（mm-iteration-engine 框架，R2），包含三道题的可运行算法、验证结果与迭代状态。

## 目录结构
- `03_Code/`
  - `notebooks/`：问题一分析 5 个修复版 notebook（main1.1~1.5_fixed.ipynb）+ 附件1-4.xlsx + results/
  - `p1_kpss.py`：问题一 ADF+KPSS 交叉验证（R2 新增）
  - `build_p2_data.py`：问题二共享输入 `output/第二问预处理.xlsx` 重建（论文公式：定价=进价x损耗率/(1-损耗率)+前一天售价）
  - `p2_predict.py`：问题二 ARIMA(5,1,0) 预测 7.1 销量/成本加成定价/批发价
  - `p3_optimize.py`：问题三补货定价多场景优化（复现原 Solver + 改进选品）
  - `output/`：预测与优化结果（xlsx）
- `00_State/`：决策日志 decision_log.json、R1/R2 迭代报告、N4 dashboard
- `09_Log_Record/version_update.md`：版本更新记录

## 运行环境
Python 3.9+，依赖：`pip install pandas numpy matplotlib seaborn scipy openpyxl python-docx arch statsmodels jupyter`

## 复现步骤
1. 问题一：进入 `03_Code/notebooks/`，按 1.1→1.5 顺序执行（附件1-4.xlsx 已在同级目录）
2. 问题二：`python build_p2_data.py` → `python p2_predict.py`
3. 问题三：`python p3_optimize.py`（输出多场景对比）

## 协作规范
- main 分支受保护，禁止直接提交；所有变更走 dev/<名字> 分支 + Pull Request 合并
- 各成员分支命名：dev/姓名拼音（例：dev/litianyu）

## R2 关键结果
- 问题二预测：销量/批发价与原结果 corr=1.0000；成本加成定价 corr=0.9967，覆盖 117/186（原版仅 49/245 非零）
- 问题三优化：场景0 精确复现原 Excel Solver 利润 1532.29；场景2（选品 27 种）改进至 1407.34（+6.2%）
- 综合评分 7.5，决策 pass_continue（详见 00_State/R2_报告.md）
