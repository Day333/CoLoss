# Imputation

| 项目 | 设置 |
|---|---|
| 模型 | iTransformer、DLinear、TimesNet、PatchTST、BRITS、GRIN；共用训练、验证、测试和缺失掩码 |
| DLinear | 原有移动平均分解和趋势／季节两路线性层；默认共享参数，--individual 启用逐变量参数 |
| TimesNet | 周期选择与二维 Inception 卷积；--top-k、--num-kernels 控制周期数和卷积核数；自动绑定变量数和日历特征数 |
| PatchTST | 逐变量分块编码和填补头；--patch-len、--patch-stride 控制分块；只在观测位置计算窗口归一化统计量 |
| BRITS | 官方多变量 RITS 的两个方向，保留时间衰减、特征回归和原始线性融合门；人工遮挡最终重构 + 六个可见重构分支损失之和 + 双向填补一致性；后两项权重默认1、0.1；无分类头 |
| GRIN | 原始 BiGRIL、图 GRU、空间解码器、节点嵌入和 MLP 融合；人工遮挡最终重构 + 四个辅助预测在所有原本可观测位置的损失之和，--auxiliary-weight 默认1 |
| 数据 | ETTh1、ETTh2、ETTm1、ETTm2、ECL、Weather、BeijingAir、ItalyAir、PhysioNet2012；另支持 Traffic 和自定义宽格式 CSV |
| 默认窗口 / 缺失率 | 原有数据96；BeijingAir 24、ItalyAir 12、P12 48；缺失率0.25，批量脚本覆盖0.125、0.25、0.375、0.5 |
| 时间切分 | ETT 使用前12/4/4个30天月；BeijingAir 按2015/07、2016/05分界；ItalyAir 60%/20%/20%；其余 CSV 默认70%/10%/20% |
| 窗口步长 | 新增两种空气质量数据默认等于窗口长度，原有 CSV 默认1；窗口不跨切分边界 |
| P12 样本 | 子集A；每位患者48小时，重复变量／小时取均值；小时0..47，35个变量，保留自然缺失，移除无时序信息的患者 |
| P12 切分 | 按死亡标签分层，先留20%测试，再留剩余的20%验证，约64%/16%/20%；--split-seed 默认2026，与遮挡种子独立；标签只用于切分 |
| P12 监督 | 沿用统一管道，在训练、验证、测试中人工遮挡原本可观测的位置；自然缺失不生成标签；时间特征为相对小时 |
| P12 极稀疏样本 | 仅1个有效观测的患者也保留；该观测作为监督，输入允许全缺失 |
| 标准化 | 只在训练集拟合，统计量随 checkpoint 保存 |
| 缺失掩码 | 训练按 epoch 更新；验证、测试按种子和窗口位置固定，独立于 batch size |
| 监督和指标 | 公共主损失和指标使用人工遮挡且原本有真值的位置；三个填补模型另保留上列重构／辅助分支，自然缺失不作为标签；BRITS 一致性仅比较两方向预测，不需要标签 |
| 验证 / 早停 | MSE；测试在选择最佳验证 checkpoint 后执行一次 |
| checkpoint 复测 | 默认使用保存的 batch size；TimesNet 按 batch 平均频谱选周期，手动改变 batch size 可能改变预测 |
| 损失 | mse、fredf、dbloss、coloss；前三个填补模型的重构分支同步切换所选损失，模型结构及一致性约束保持不变 |
| FreDF | 时域 masked MSE 与原时间网格上零掩码残差的 rFFT 模长均值加权；--frequency-weight 默认0.5，时域权重为1减该值；不压缩时间点 |
| DBLoss | 掩码归一化 EMA 分解；只在有效监督位置计算季节 MSE 和趋势 MAE，保留原有 detach 尺度平衡；--db-alpha 默认0.2、--db-beta 默认0.5；完整掩码等价于原始 DBLoss |
| CoLoss | --cv-alpha 默认0.4 乘时域 MSE，--cv-beta 默认0.6 乘 patch 对差值误差；仅比较两个端点都有真值的相同 patch 偏移位置，排除同变量／自身配对；不把自然缺失填零当真值 |
| CoLoss patch | --loss-patch-len 表示实际时间点数；默认96/48窗口取16，24/12窗口取12；末尾不足一个 patch 的位置仅补无效掩码；--num-pairs 默认4096次随机抽样，max 枚举全部合格对；无有效配对时仅保留时域项 |
| 输出 | config.json、data.json、scaler.json、history.csv、train.log、best.pt、metrics.json |
| GRIN 额外输出 | model_metadata.json 记录构图来源、变量顺序、节点数和边数；checkpoint 同时保存模型元数据和图张量 |
| 默认输出目录 | runs/imputation（位于仓库根目录） |

| 数据集 | 数据文件（相对于 data-root） | 预处理 |
|---|---|---|
| BeijingAir | imputation/BeijingAir/data.csv | 12站点×11连续变量合并为132列；排除风向，保留NA |
| ItalyAir | imputation/ItalyAir/data.csv | 分号分隔、逗号小数点；13变量；-200转为NaN，不插值 |
| PhysioNet2012 | imputation/PhysioNet2012/data.npz | 独立患者×48小时×35变量；含患者ID和仅供分层的标签 |
| 原始文件 / 来源 | imputation/各数据集/raw/；同目录preprocessing.json | 保存原始压缩包、SHA256、变量和聚合规则；P12变量选择参考[TSI-Bench官方脚本](https://github.com/WenjieDu/Awesome_Imputation/blob/main/benchmark_code/data/dataset_generating_point01.py) |
| PatchTST 短窗口 | 自动使用patch_len=4、patch_stride=2 | 适用于ItalyAir的12步窗口；窗口不少于16时默认16/8，命令行可覆盖 |

```bash
python -m Imputation.prepare --source-root /path/to/Imputation-datasets \
  --data-root dataset

python -m Imputation.run train --dataset Weather \
  --data-root dataset --mask-rate 0.25

python -m Imputation.run train --model DLinear --dataset Weather \
  --mask-rate 0.25 --moving-avg 25

python -m Imputation.run train --model TimesNet --dataset Weather --top-k 5 --num-kernels 6

python -m Imputation.run train --model PatchTST --dataset Weather --patch-len 16 --patch-stride 8

python -m Imputation.run train --model PatchTST --dataset ItalyAir

python -m Imputation.run train --model BRITS --dataset PhysioNet2012 --loss coloss --loss-patch-len 16

python -m Imputation.run train --model GRIN --dataset BeijingAir --loss dbloss

DATASETS="BeijingAir ItalyAir PhysioNet2012" MASK_RATES="0.25" GPU_ID=2 \
  bash Imputation/scripts/fredf/final/run_grin.sh

DATASETS="BeijingAir ItalyAir PhysioNet2012" MASK_RATES="0.25" GPU_ID=2 \
  bash Imputation/scripts/mse/final/run_itransformer.sh

python -m Imputation.run test --checkpoint /path/to/run/best.pt \
  --data-root dataset

python -m Imputation.run train --dataset Weather --loss fredf --frequency-weight 0.5

DATASETS="Weather" MASK_RATES="0.25" GPU_ID=2 \
  bash Imputation/scripts/mse/final/run_itransformer.sh

DATASETS="Weather" MASK_RATES="0.25" GPU_ID=2 \
  bash Imputation/scripts/mse/final/run_dlinear.sh

python -m unittest discover -s Imputation/tests -v
```

| 模型 | MSE 脚本 | FreDF 脚本 |
|---|---|---|
| iTransformer | scripts/mse/final/run_itransformer.sh | scripts/fredf/final/run_itransformer.sh |
| DLinear | scripts/mse/final/run_dlinear.sh | scripts/fredf/final/run_dlinear.sh |
| TimesNet | scripts/mse/final/run_timesnet.sh | scripts/fredf/final/run_timesnet.sh |
| PatchTST | scripts/mse/final/run_patchtst.sh | scripts/fredf/final/run_patchtst.sh |
| BRITS | scripts/mse/final/run_brits.sh | scripts/fredf/final/run_brits.sh |
| GRIN | scripts/mse/final/run_grin.sh | scripts/fredf/final/run_grin.sh |

| 模型 | DBLoss 脚本 | CoLoss 脚本 |
|---|---|---|
| BRITS | scripts/dbloss/final/run_brits.sh | scripts/coloss/final/run_brits.sh |
| GRIN | scripts/dbloss/final/run_grin.sh | scripts/coloss/final/run_grin.sh |
