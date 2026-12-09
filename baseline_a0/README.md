# Multiband A0 五库复跑

本目录独立使用 Git 记录复跑源码、协议和数值结果。复跑以 ORM-UIE V2 匹配对照中的 A0、seed 42 为准。使用归档的 `train_local.py`、模型、损失和数据加载逻辑。每个数据集均重新初始化 A0，只有本次运行自己的第一段末轮检查点可用于追加阶段。参数量为 115,230。

| 数据集 | 训练 / 验证 / 测试 | seed 42 训练轮数 |
|---|---:|---:|
| UIEB | 711 / 89 / 89 | 96 |
| LSUI | 3390 / 425 / 428 | 96 |
| UFO | 1196 / 298 / 120 | 64 |
| EUVP-s | 1744 / 218 / 219 | 64 |
| EUVP-d | 4415 / 550 / 555 | 64 |

第一段为真实配对数据、256×256 RGB、batch 8、成对水平翻转、AdamW（初始 0.001，weight decay 0.001）、64 轮余弦到 0.00004、梯度裁剪 5。原版逐图 log-MSE、L1、局部 SSIM 及可信边缘监督保持原样。96 轮预算使用独立 32 轮追加段，加载第一段末轮模型，重置优化器，以 0.00008 余弦降到 0.00004。以两段最高的验证 PSNR 选同一个权重进行测试。硬件和 PyTorch 版本与历史本机实验不同，允许数值差异。

服务器为 school-gpu，环境为 CDF_FFT。工作目录为 `/home/user/multiband_a0_reproduction_20261207`。引用已经逐图核验的历史清单与缓存。测试对同库浮点预测做裁剪，不经过图片量化或重新编码。PSNR 和 Gaussian11 SSIM 比较同库参考图，UCIQE 使用项目既有归一化 Lab 实现，UIQM 使用既有 RGB Block10 实现，LPIPS 使用 PyIQA 的 VGG v0.1。所有分数先逐图计算再取平均。按库保存逐图 CSV 与权重哈希。只有一个种子，种子间标准差留空。

服务器每组完成后写出 `results/<dataset>/s<seed>/summary.json` 和 `per_image.csv`，并更新 `results/quality_by_seed.csv` 与 `results/quality_summary.csv`。训练日志和检查点保存在服务器。用 `Sync-Results.ps1` 将数值结果取回本地作版本记录。
