# 图像模型进展复核记录 · 2026-12-01

本轮在 2026-11-16 收录边界基础上，核查近期中文图像生成、编辑、设计分层及相关基模路线。以官方发布、作者代码、模型卡和公开文件目录为依据；发布日期、论文提交日、仓库创建日及文档更新日分别处理。本轮没有下载完整模型、运行推理或复现性能。

## 本轮新增

| 模型 / 版本 | 日期依据 | 核查结果与收录位置 | 主要来源 |
| --- | --- | --- | --- |
| SenseNova-U1.6 | 官方发布 11 月 24 日；HF 仓库创建于 11 月 16 日，不作为发布日期 | 开放权重：沿用 NEO-unify 架构，增加原生自修正、多专家多奖励后训练；4/8 步 LoRA 与量化归入本版本 | [中文官方发布](https://sensetime.com/cn/news/sensenova-u1-6-open-source-20261124-1152)、[版本说明](https://github.com/OpenSenseNova/SenseNova-U1/blob/main/docs/u1.6_model.md)、[模型卡](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT) |
| Ming-Image-0.2-Design | HF 权重仓库 11 月 25 日上线 | 开放权重：6B DiT、条件模块另计，文字密集设计与 RGBA，默认 2K / 12 步；MIT | [模型卡](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)、[代码](https://github.com/inclusionAI/Ming-Image) |
| Ming-Image-0.2-Design-Layer | 12 月 1 日 13:44:06 UTC 更新 README | 待开放 / 权重待核实：角色部件、框选对象与一般设计分层；有官方示例不等于已验证模型文件可下载 | [固定文档提交](https://github.com/inclusionAI/Ming-Image/commit/859376435bb8215184ee83cdb861ae61a65c3e71) |
| Nemotron-Labs-Image-30B-A3B | 论文 11 月 23 日提交；HF 仓库创建于 9 月 24 日，不作为公开发布日期 | 开放研究权重：自回归视觉 tokens + 图像 tokenizer，渐进中期训练与 GRPO；非商业研究许可 | [论文](https://arxiv.org/abs/2611.31358)、[模型卡及文件](https://huggingface.co/nvidia/Nemotron-Labs-Image-30B-A3B) |
| AMD Nitro-P | 技术博客 11 月 20 日；HF 上传 11 月 21 日；代码公告 11 月 23 日 | 开放研究权重：E-MMDiT + 轻量 U-Net，像素空间生成，四个 512/1024 常规及一步检查点；中文能力待测 | [官方博客](https://rocm.blogs.amd.com/artificial-intelligence/nitro-p/README.html)、[实际代码目录](https://github.com/AMD-AGI/Nitro-E/tree/main/Nitro-P)、[权重](https://huggingface.co/amd/Nitro-P) |
| Kling Image 4.0 | 官方发布稿 11 月 17 日 | 闭源对标：发布方称原生 8K、最多 2,000 字符、简繁中文与字体编辑，以及最多 10 张组图 | [官方发布稿，由 Media OutReach 分发](https://www.streetinsider.com/Media%2BOutReach/Kling%2BAI%2BLaunches%2BKling%2BImage%2B4.0%2Bwith%2BPhotographic%2BRealism%2Band%2BNative%2B8K%2BGeneration/27361919.html) |
| Ideogram 4.6 | 官方模型页 11 月 19 日 | 闭源对标：4K、五张生成参考图、可选 mask、多轮精确编辑；Very low 仅至 2K | [官方模型页](https://ideogram.ai/models/4.6/)、[API](https://developer.ideogram.ai/v2/api-reference/images/generate/ideogram-4-6) |
| MAI Image 2.7 / Flash | 微软模型卡记录 2.7 发布于 11 月 17 日 | 闭源对标：2.7 为 20B 非嵌入参数，32K 上下文，总像素上限 4,194,304；Flash 独立参数 / 时延未核实 | [官方模型卡](https://microsoft.ai/pdf/MAI-Image-2.7-Model-Card.pdf) |

## 公开权重文件核验

2026-12-01 直接读取 Hugging Face 公开模型 API 的 `siblings` 列表，未申请或接受受限下载许可。这里只验证文件目录与元数据，不代表已完整下载、校验权重哈希或成功运行。

| 仓库 | 文件证据 | 状态 |
| --- | --- | --- |
| `sensenova/SenseNova-U1.6-8B-MoT` | `model-00001-of-00008.safetensors` 至 `model-00008-of-00008.safetensors`；共 19 个文件；模型卡 Apache-2.0 | 确认实际分片 |
| `inclusionAI/Ming-Image-0.2-Design` | transformer 5 个分片、MLLM 7 个分片，以及 connector、MLP、VAE；共 40 个文件；MIT | 确认实际分片 |
| `nvidia/Nemotron-Labs-Image-30B-A3B` | 根目录 32 个模型分片及 `Nemotron-Labs-Image-Tokenizer/model.safetensors` | 确认实际分片；许可按模型卡的非商业研究与评估范围记录 |
| `amd/Nitro-P` | `Nitro-P-512px.safetensors`、`Nitro-P-1024px.safetensors` 及两个 `-dist` 文件 | 确认四个检查点；HF 无模型卡 / 独立许可说明，代码 MIT 不自动等同于权重许可 |
| `inclusionAI/Ming-Image-0.2-Design-Layer` | HF `/api/models/inclusionAI/Ming-Image-0.2-Design-Layer` 返回 401；ModelScope 同名仓库的 `/repo/files?Revision=master&Recursive=true` 返回 404 | 未确认公开载荷；状态不等同于断言模型不存在或永不开放 |

## 必须保留的边界

- **主版本与衍生模型**：U1.6 是沿用 U1.5 架构的官方主版本升级，Ming 0.2 也沿用既有推理框架，均不称为全新架构。继续沿用上轮边界：TailSteer 等专项后训练、LoRA、量化与社区转换不单独记为新基模。
- **SenseNova 评测归属**：中文官方发布明确把约 10% 美学增益、UltraTextBench 86.04 → 92.28（约 7% 相对提升）归于 **U1.6 Lite** 服务评测。部分仓库概述写得更宽泛，本轮不将这些数值归给开放 BF16 权重、4/8 步适配器或用户的改字任务。自修正是额外审阅 / 生成流程，不能与单次生成混用推理预算。
- **Ming 两种任务**：0.2-Design 已有完整权重，0.2-Design-Layer 本轮只确认新增文档。生成模型的 RGBA 输出不等同于分层；80 GiB 是官方验证配置，不是已证明的显存下限。中文小字、精确版式与重组一致性均未实测。
- **NVIDIA 系统与模型**：独立图像模型输出栅格图；VisualCreation 的规划、候选选择、代码和渲染检查包含其他组件。VisionCode 权重仍在发布计划中；论文中的系统成绩不能当作开放图像模型单次生成的成绩。四张 H100 是官方参考配置，不是最低硬件需求。
- **Nitro-P 代码与性能**：博客给出的独立 `AMD-AGI/Nitro-P` 代码链接未能读取；实际代码在 `AMD-AGI/Nitro-E/Nitro-P`，本轮采用后者。一步吞吐测量使用 MI300X、batch=32，不能转写为单请求延迟；不套用 Nitro-E 的 304M 参数量到 Nitro-P。
- **闭源规格**：Kling 的 8K、字数和平台图文分层来自发布方说明，未复现或核实 PSD / RGBA 多层导出。Ideogram 按接口和质量档区分规格。MAI 的上限是总像素面积，不是单边 2048；Flash 的独立参数与时延不由主版本推定。

## 其他官方目录复查

只读检查了 [Qwen](https://huggingface.co/Qwen)、[Tongyi-MAI](https://huggingface.co/Tongyi-MAI)、[OpenMOSS-Team](https://huggingface.co/OpenMOSS-Team)、[black-forest-labs](https://huggingface.co/black-forest-labs)、[MiniMaxAI](https://huggingface.co/MiniMaxAI)、[baidu](https://huggingface.co/baidu) 的相关公开模型目录。实际查询范围内未发现需要替换已收录主版本的新图像基模；不将社区量化、提示词模型、审核工具或语言 / 视觉理解模型列为图像生成升级。目录查询不是全网穷尽检索，也不覆盖未公开或仅托管的版本。

本轮推荐次序属于选型判断：中文生成 / 改字优先验证 U1.6；文字密集设计验证 Ming 0.2；分层等待 0.2-Layer 实际权重确认。NVIDIA 与 AMD 条目用于补充基模研究路线，中文文字能力尚无本仓库实测支持。
