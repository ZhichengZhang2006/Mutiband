# Multiband A0 基线包

本包包含 **MultibandEnhancer 原始 A0**，共 115,230 个参数。五份权重来自 2026 年 12 月 7 日在 school-gpu 完成的 seed 42 复跑。UIEB、LSUI、UFO、EUVP-s、EUVP-d 各自独立训练，并在各自的验证集上选权重。下面的分数对应五份不同权重。

## 直接推理

解压后在本目录运行。推理需要 PyTorch 2.1 或更新版本、NumPy 和 Pillow 9.1 或更新版本。CUDA 可用时默认使用 GPU，CPU 也支持。

```text
python -m portable.infer --dataset UIEB --input input.jpg --output enhanced.png
```

`--dataset` 决定使用哪份权重。默认先将输入按 Pillow 双线性缩放到 256×256，与正式测试的输入尺寸一致。加 `--native` 可保留原图尺寸，脚本会复制填充后裁回原大小。这是额外的推理选项，下表为 256×256 测试分数。脚本保存 8 位 PNG，正式指标在保存之前的裁剪浮点预测上计算。

## 正式测试结果

先按验证集 PSNR 选检查点，再在对应测试集逐图评分并取均值。LPIPS 为 VGG v0.1。UCIQE 使用项目的归一化 Lab 口径，UIQM 使用 RGB Block10 口径。

| 数据集 | 训练 / 最佳轮次 | 测试图数 | PSNR ↑（dB） | SSIM ↑ | UCIQE ↑ | UIQM ↑ | LPIPS-VGG ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| UIEB | 96 / 54 | 89 | 24.0297 | 0.91308 | 0.35527 | 3.54146 | 0.12176 |
| LSUI | 96 / 89 | 428 | 29.4123 | 0.92381 | 0.33491 | 3.42589 | 0.13469 |
| UFO | 64 / 54 | 120 | 28.1389 | 0.87061 | 0.34957 | 3.37392 | 0.18856 |
| EUVP-s | 64 / 64 | 219 | 29.2497 | 0.90176 | 0.33915 | 3.40362 | 0.17221 |
| EUVP-d | 64 / 33 | 555 | 22.7831 | 0.91441 | 0.29889 | 3.46419 | 0.24607 |

- [基线设计与创新点说明](创新点说明.md)解释模型做了什么，以及这些成绩支持哪些结论。
- [完整数值](results/quality_by_seed.csv)与 `results/各数据集/s42/per_image.csv` 保存 1,411 条测试记录及其汇总。各组 `selection.json` 提供原始检查点路径和 SHA-256。
- `checkpoints` 保存五份字节未改动的验证最优检查点；命名为 `数据集_A0_s42.pt`。A0 训练时完整保存了优化器等状态，本包收录的文件用于复核和推理；继续原实验应使用服务器上的相应 `last.pt`。
- `VERSION.json`、`results/provenance.json` 记录源提交、结果提交和服务器环境。 `SHA256SUMS.txt` 可核对归档内容。

## 按原协议重新训练

训练和评分源码、15 份划分清单及数据哈希都在包内。原始图像、缓存和 LPIPS 的预训练文件需要另外准备。源码、划分与执行预算见 [原训练说明](README.md) 和 `protocol.json`。本次正式复跑使用 school-gpu 的 CDF_FFT、PyTorch 2.1.0+cu118 和 CUDA BF16 主干。清单包含历史数据路径，缓存脚本通过数据根目录重新定位图像。

```text
python -m portable.prepare_cache --data-root /path/to/UnderWaterDataset UIEB LSUI UFO EUVP-s EUVP-d
```

缓存脚本按清单逐图校验解码 RGB。训练入口为 `run_a0.py`，源提交通过环境变量 `A0_SOURCE_COMMIT` 传入，值见 `SOURCE_COMMIT`。需要支持 BF16 的 CUDA、SciPy、scikit-image、PyIQA 以及匹配的 VGG16 与 LPIPS-VGG v0.1 权重。本次部署的 `launch.sh` 保留了 school-gpu 的设置。**重跑前请把当前结果另外保存或在新目录执行，以免现有评分被当成已完成组跳过。**
