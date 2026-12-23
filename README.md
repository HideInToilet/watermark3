# GeoPilotBind 几何同步实验

裁剪或旋转会打乱图像中水印的位置。GeoPilotBind 先估计几何变换，再尝试恢复编号和核验画面。在 32 个来源的配对实验中，**Geo 通过 90/160 次几何处理后的认证**，PilotBind Lite 通过 0/160 次。要求同一来源的五项几何处理全部通过时，Geo 只保留 2 个来源。裁剪叠加压缩仍是主要难点。

[几何模型](pilotbind/v4_geopilot.py) · [配对记录](evidence/paired_geometry.csv) · [复算程序](experiments/paired_geometry.py)

## 与主方法的直接对照

从 PilotBind Lite 的新来源提取 16 个连续组，每组包含 COCO 与 SDP 各一个合格来源。按文档中的顺序取首个符合内容筛选的来源，未按检测结果选择。两个系统使用相同的来源提示词和 SD 2.1 Base 一阶 DPM 渲染器，各自签发图像。方法间的像素、签发成本、校准和密钥分组不同。Geo 使用 v4 的小波、导频、盲对齐和内容核验组件，另用 24 个旧来源校准。下面是移植结果，与下文的 DDIM 生成协议分开。

每行 32 个来源。编号列统计编号恢复正确，认证列还要求验证通过。两次裁剪加压缩均先中心裁剪再缩放回原尺寸。

| 条件 | Lite 编号 | Lite 认证 | Geo 编号 | Geo 认证 |
|---|---:|---:|---:|---:|
| 原图 | 32 | 32 | 32 | 32 |
| JPEG 25 | 32 | 32 | 31 | 29 |
| 中心裁剪 90% | 0 | 0 | 28 | 27 |
| 偏心裁剪 80% | 0 | 0 | 18 | 17 |
| 旋转 +10° | 0 | 0 | 28 | 27 |
| 裁剪 90% 再 JPEG 50 | 0 | 0 | 14 | 14 |
| 裁剪 90% 再 JPEG 25 | 0 | 0 | 6 | 5 |
| 五项几何同时通过 | 0 | 0 | 3 | 2 |
| 七项同时通过 | 0 | 0 | 3 | 2 |

Lite 在五类几何处理中均未检出编号。Geo 在 160 次几何查询中读对 94 次，90 次通过。160 次查询来自 32 个来源。要求五项同时通过的配对差为 2 个来源，按 16 个来源组计算双侧符号翻转 p = 0.50。Geo 在 JPEG 25 上少保住三张，两种方法各有 224 次正常与几何处理查询，均无错编号通过。另测 32 张相同自然图，均未通过。

每种方法计入上述 224 次查询和 32 次自然图查询，合计 256 次。Lite 每次读 20 步，平均 0.585 秒。Geo 每次先反演 50 步，另做 402 次候选复核，平均 4.296 秒。耗时包括本实验的批处理与读出开销。完整系统差异受签发和读出同时影响。Geo 共用一个研究用配置，不能将 16 个配对组解释为 16 个独立的 Geo 密钥。此处没有测试改写、Imprint 或总体安全性。

逐样本记录不包含提示词、像素和密钥。

## v4.1 的 DDIM 实验

SD 2.1，校准 24 个来源，测试 32 个来源。每个来源重复测试多种处理。下表中每行的分母是查询次数。同步包含符号恢复，认证通过还需满足内容判定。

| 条件 | 查询数 | 同步成功 | 认证通过 |
|---|---:|---:|---:|
| 原图与七项常规处理 | 256 | 255 | 244 |
| 六项裁剪与旋转 | 192 | 180 | 175 |
| 裁剪后叠加 JPEG | 64 | 32 | 28 |
| 全部八项几何处理 | 256 | 212 | 203 |

六项几何条件包括中心裁剪 90% 和 80%、偏心裁剪 80%、两个方向的旋转及旋转加裁剪。最后一行合并第二、三行。53 次几何失败中 44 次未完成同步，9 次在同步后被拒绝。裁剪叠加 JPEG 50 时通过 19/32，叠加 JPEG 25 时通过 9/32。

同一来源同时满足常规八项并拒绝 SD 2.1 Reprompt 的有 21/32。再要求五项几何条件都通过后为 17/32。这个联合数没有覆盖偏心裁剪和两项裁剪加 JPEG。原表 BlackBoxImprint 放行 0/12。不同读取设置下的补充样本分别报告，不能拼成一个更大分母。

[评测条件](experiments/run_geopilot_v4_sota.py) · [v4.1 计数](reports/v4_1_fair_sota/geopilot_v4_1_summary.json) · [基线汇总](reports/v4_1_fair_sota/geopilot_v4_baselines_summary.json) · [补充评测](reports/v4_1_fair_sota/sota_fair_patch_summary.json)

## 离线复算

Python 3.10 及以上版本的标准库即可从逐条记录重建配对结果，并核对 v4.1 汇总表。v4.1 只提供汇总计数，无法从中还原逐图结果。

```sh
python -B -m experiments.paired_geometry
python -B -m unittest discover -s tests -p "test_geo_evidence.py" -q
python -B -m unittest discover -s tests -p "test_paired_geometry.py" -q
```

完整数值测试使用 Python 3.10 和[测试依赖](requirements.txt)。安装后运行 `python -B -m unittest discover -s tests -q`。数学模拟基于理想化假设，无法单独证明使用固定投影、多轮更新和反馈的完整系统具有相同分布。

模型实验仅在获准的远程设备运行。用 `python -B -m experiments.run_geopilot_v4_sota --help` 查看输入、模型及输出路径参数。v4 直接复用 v2 的生成器和 v3 的几何处理函数。[早期实验源码](https://github.com/HideInToilet/watermark3/tree/9630f709c225bc5d56575309df9d034d5766c501/experiments)与[历史结果](https://github.com/HideInToilet/watermark3/tree/9630f709c225bc5d56575309df9d034d5766c501/reports)按原协议归档。
