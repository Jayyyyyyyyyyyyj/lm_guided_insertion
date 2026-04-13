# LM-Guided Insertion 攻击项目

## 项目简介
本项目实现了 LM-Guided Insertion 对抗攻击方法，针对神经机器翻译（NMT）系统，通过在源句中插入特定 tokens，使模型忽略单字句子的翻译，实现攻击效果。

## 项目演示视频
[点击观看演示视频](https://b23.tv/VmdF3s0)

## 项目结构
- lm_guided_insertion.py  核心攻击代码
- download_models.py      模型下载脚本
- requirements.txt        依赖环境
- README_offline.md       说明文档

## 运行环境
pip install -r requirements.txt

## 运行方法
python lm_guided_insertion.py
