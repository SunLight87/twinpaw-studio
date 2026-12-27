# TwinPaw Studio 升级架构规范：融合 `Advise Project Approach`（90% 成熟复用）与 `NeuroArxiv`（10% 前沿论文深读）

> 生成日期：2026-12-27  
> 参考方法论：
> 1. **Advise Project Approach** (`AaravKashyap12/advise-project-approach`) — 证据优先、反“唯 Star 论”、真实成本配额核验、明确失败边界的 90% 工程复用框架
> 2. **NeuroArxiv** (`UditAkhourii/neuroarxiv`) — 真实 arXiv HTTP 抓取 + 多子 Agent 严格隔离精读 + 评分聚类 + 收敛单一最优路径（THE PATH）的 10% 前沿算法决策框架

---

## 一、两大开源技能的核心设计理念与本项目整合方式

### 1. 从 `Advise Project Approach` 吸收的 5 条硬核工程机制
1. **证据台账先于拍板（Receipts before Recommendation）**：每个架构、库和定价判断都必须附带来源、核验日期、支持范围与局限，绝不凭“免费档宣传语”或“GitHub Star 多”盲选技术栈。
2. **同类项目“可迁移 vs 不可照搬”剥离（Comparable Bias Controls）**：对 `FurFrame`、`PawFund Pulse`、`PawFund Coach` 等同赛竞品逐项拆分“哪些架构值得迁移（如 `/judges`、5 折 GroupKFold、Python↔JS 比特级一致性测试、一行 `widget.js`）”，以及“哪些绝不能照搬（如纯合成数据、仅做 B 端拍照批评、缺视觉双胞胎路由）”。
3. **三阶段真实成本核验（Prototype / Launch / Growth）**：核查官方硬配额上限（而非只看“Free Tier”口号），提前暴露单文件体积上限、日读写上限等真实瓶颈。
4. **反证与失败条件约束（Failure Conditions）**：每个推荐方案必须明确写出“在什么数据或实验证据下，该方案将不再成立、应触发切换”。
5. **90% 常规需求坚决复用成熟方案**：UI 框架、静态托管、推理运行时、宠物抠图底座、基础构图、树模型导出、表单防刷全部直接采用商用合规（MIT / Apache-2.0 / BSD-3）现成轮子，把单人有限时间集中砸在 10% 决定胜负的差异化算法上。

### 2. 从 `NeuroArxiv` 吸收的 4 阶段前沿科研决策闭环
1. **严格前置准入（Pre-flight Gate）**：只对“朴素写法会失效、重构代价高、存在学术先验方法”的 **10% 前沿核心问题** 触发文献深读，绝不给普通 CRUD 浪费算力。
2. **真实 API 抓取 + 礼貌限流（Phase 1 Fetch）**：直接请求 `https://export.arxiv.org/api/query` 获取真实 Atom XML，按学科分类逐个拉取（请求间停顿 ≥3 秒），零编造论文编号与实验数据。
3. **严格隔离的并行子 Agent 精读（Phase 2 Diverge）**：每篇论文单独派发 1 个独立子 Agent，**该子 Agent 只看到当前构建问题 + 这 1 篇论文的标题与摘要**，彼此完全隔离（防止交叉污染成泛泛综述），统一输出结构化 JSON（`approach`、`borrow`、`limitation`、`relevanceNote`）。
4. **打分、聚类、提炼先验陷阱并收敛到“唯一推荐路径”（Phase 3 Converge）**：不做“给你 5 个方向自己挑”的甩手掌柜，而是从全部论文的 `limitation` 中汇总**先验踩坑清单（Prior-Art Pitfalls）**，并收敛为一条可直接写代码落地的 **THE PATH**。

---

## 二、TwinPaw Studio 的「90% 成熟复用 vs 10% 前沿实验」全栈拆解

### 1. 90% 成熟复用层（零重复造轮子，100% 商用合规）

| 子系统 | 复用现成方案 | 许可证 | 复用理由与边界 |
| :--- | :--- | :--- | :--- |
| 前端工程与界面 | Vite + React + TypeScript + Tailwind CSS | MIT | 生态成熟、AI 编码准确率最高、静态构建产物极轻 |
| 浏览器神经网络运行时 | `onnxruntime-web` (`microsoft/onnxruntime`) | MIT | 原生支持 WebGPU → WASM 自动回退，首次加载后浏览器持久化缓存 |
| 宠物前景分割 / 抠图 | 预训练 `u2netp.onnx` (`xuebinqin/U-2-Net`) | Apache-2.0 | 仅 4.6 MB（INT8 可进一步压缩），直接复用现成权重，绝不从零训练抠图网络；避开非商用的 `RMBG` 与 AGPL 的 `@imgly/background-removal` |
| 局部图像精修与贴纸渲染 | 原生 HTML5 Canvas 2D + `smartcrop.js` | MIT | 浏览器零成本完成柔焦背景、影棚色卡、杂志排版与透明 PNG 贴纸导出 |
| 表格建模与端侧导出 | `LightGBM` + `scikit-learn` + `m2cgen` / `onnxmltools` | MIT / BSD-3 / Apache-2.0 | 直接把树模型与线性校准表编译为 <30 KB 零依赖纯 JS/ONNX，实现 Python↔JS `<1e-6` 数值一致性 |
| 静态托管与防刷底座 | Cloudflare Pages + Turnstile + 可选 Workers/D1 | 免费商用档 | 见下方已核验官方配额台账 |
| 图像指纹查重基础 | 自研 20 行 dHash + 余弦向量检索（训练侧参考 `idealo/imagededup`） | MIT / Apache-2.0 | 避开 GPL v3 的 `aetilius/pHash` |

### 2. 经核验的托管与运行成本台账（Observed: `2026-12-27`）

依据 `developers.cloudflare.com` 官方文档实测核验（非营销口号）：

| 服务与层级 | 已核验官方免费配额与硬约束 | Prototype（评审/早期） | Launch（1,000 MAU） | Growth（50,000 MAU）与瓶颈触发点 |
| :--- | :--- | :--- | :--- | :--- |
| **Cloudflare Pages (Free)** | 带宽/请求**不限量免费**；**单文件硬上限 25 MiB**；最多 20,000 文件；500 次构建/月 | \$0.00 / 月 | \$0.00 / 月 | 仍为 \$0.00（前提：每个 ONNX 模型严格控制在 **< 20 MiB**；超过 25 MiB 须改放 Cloudflare R2） |
| **Cloudflare Workers (Free)** | **100,000 请求/天**；10 ms CPU/次；128 MB 内存 | \$0.00 / 月 | \$0.00 / 月（1,000 MAU 日均约 200–500 次模拟账本写入） | 超过 10 万次/天需升级 Paid（\$5/月起）；**注意：纯浏览器推理不消耗 Workers 次数** |
| **Cloudflare D1 (Workers Free)** | **500 万行读/天**；**10 万行写/天**；单库 **500 MB**；总存储 5 GB | \$0.00 / 月 | \$0.00 / 月（超限后会返回错误直到次日 00:00 UTC 重置） | 写超 10 万行/天或库超 500 MB 需切换 Paid / 定期归档汇总表 |
| **Cloudflare Turnstile** | 免费不限商业/非商用调用（受合理使用政策约束） | \$0.00 / 月 | \$0.00 / 月 | 无硬性计费门槛 |
| **端侧 AI 推理** | 全部在用户设备浏览器执行（WebGPU/WASM） | **\$0.00** | **\$0.00** | **\$0.00**（线性扩展无边际云 GPU 费用） |

> **关键工程发现（来自成本核验）**：Cloudflare Pages 的 **25 MiB 单文件上限** 是真实硬约束！因此我们的模型体积预算必须锁死在：`u2netp` (~2–4.6 MB) + 统一多任务视觉主干 `MobileNetV3-Large / ConvNeXt-Tiny INT8` (~5–12 MB) + 表格/文本模型 (< 50 KB) + 紧凑双胞胎向量索引 (< 200 KB) = **总静态权重 < 17 MB，单文件均 < 12 MB**。

---

## 三、10% 前沿实验层：`NeuroArxiv` 真实文献检索与 12 子 Agent 隔离精读报告

### 1. Searched（检索范围）
* **目标前沿机制**：在 `< 15 MB` 浏览器端侧算力预算下，联合攻克：① 无状态/弱状态下的公平视觉双胞胎路由（抑制马太效应）；② 单次前向可解释宠物构图与自动影棚裁剪增益；③ 单主干校准概率与零额外模型 OOD 非宠拒识。
* **检索分类与真实抓取结果**：通过 `export.arxiv.org/api/query` 串行抓取 `cs.IR`、`cs.CV`、`cs.LG`、`cs.AI` 共 6 组查询、筛选 **12 篇真实 arXiv 论文**，并派发 **12 个独立并行 `research` 子 Agent（strictly isolated）** 逐篇完成发散精读。

### 2. Papers Read（按架构聚类与评分 `[rel / prac / rig]`）

#### 聚类 A：随机期望曝光与动态跨轮公平路由（解决马太效应）
1. **`2205.00048v1`** — *Joint Multisided Exposure Fairness for Recommendation* (Wu et al., 2022) `[rel9 prac9 rig8]`  
   将信息检索中的期望曝光框架扩展到双边（消费者/生产者群体），通过优化**随机化重排策略（Stochastic Ranking Policy）**实现群体级公平曝光。
2. **`2309.02322v1`** — *Fairness of Exposure in Dynamic Recommendation* (Mansoury & Mobasher, 2023) `[rel9 prac7 rig8]`  
   实证证明在多轮反馈动态环境中，反复独立套用“静态单轮去偏算法”会在长期失效，必须引入**跨轮累计曝光状态调整**以维持长期公平。
3. **`2504.04752v3`** — *Investigating Popularity Bias Amplification in Recommender Systems* (Kowald, 2025) `[rel7 prac8 rig7]`  
   跨领域实证分析流行度放大与算法校准质量的关系，提供“曝光-流行度相关性”和“分层校准偏差”审计范式。
4. **`2211.01154v1`** — *Mitigating Popularity Bias in Recommendation with Unbalanced Interactions: A Gradient Perspective* (Ren et al., 2022) `[rel5 prac4 rig8]`  
   从梯度方向与幅值视角对热门/冷门实体做推理期嵌入修正，但依赖历史交互梯度记录。
5. **`2206.08495v5`** — *Yankee Swap: a Fast and Simple Fair Allocation Mechanism for Matroid Rank Valuations* (Viswanathan & Zick, 2022) `[rel3 prac3 rig9]`  
   离线集中式不可分物品公平分配算法，适合离线排期而不适合浏览器无状态即时路由。

#### 聚类 B：单次前向共享空间特征与可解释美学裁剪（升级笼拍变棚拍）
6. **`1911.10492v1`** — *Image Cropping with Composition and Saliency Aware Aesthetic Score Map* (Tu et al., 2019) `[rel9 prac9 rig8]`  
   通过单次全卷积前向生成共享的**构图+显著性感知美学得分图**，所有候选裁剪框复用同一张得分图并按框内相对坐标加权评分，兼具速度与可解释性。
7. **`2309.02861v1`** — *Image Aesthetics Assessment via Learnable Queries* (Xiong et al., 2023) `[rel8 prac9 rig8]`  
   冻结预训练视觉编码器，仅通过少量**可学习美学查询向量（Learnable Queries）**从特征图中按内容提取审美线索，既避免注意力发散，又极大节省参数量。
8. **`2004.03015v1`** — *Adaptive Fractional Dilated Convolution Network for Image Aesthetics Assessment* (Chen et al., 2020) `[rel7 prac4 rig8]`  
   指出强行正方形缩放会破坏原图纵横比与构图美学，提出无参数分数空洞卷积保留原生宽高比。
9. **`1712.09048v2`** — *Automatic Image Cropping for Visual Aesthetic Enhancement Using Deep Neural Networks and Cascaded Regression* (Guo et al., 2017) `[rel7 prac5 rig7]`  
   两阶段策略（先在大型美学数据集训练 CNN 特征，再在小裁剪集上用级联回归预测裁剪框），缓解裁剪标注稀缺问题。

#### 聚类 C：单主干零开销原型距离 + 多信号门控 OOD 拒识与校准
10. **`2205.05874v5`** — *Distinction Maximization Loss (DisMax)* (Macêdo et al., 2022) `[rel10 prac10 rig9]`  
    直接替换标准线性+SoftMax 分类头为**全类原型距离 Logit（DisMax）** + 分数标签正则 + 快速后校准 + 复合 OOD 异常分，在**零额外推理开销与零新增模型参数**前提下，同时提升准确率、概率校准与 OOD 检出率。
11. **`2610.26323v1`** — *TriScore: Post-Hoc Out-of-Distribution Detection with Energy, Boundary Probes, and Transform Consistency* (Gursoy & Mansard, **2026**) `[rel9 prac8 rig9]`  
    针对单一 OOD 指标（仅看置信度或仅看能量）在分布偏移下脆弱的问题，使用**同一冻结主干**提取三个经 ID 验证集标准化的互补信号（能量先验 + 边界脆弱度 + 变换一致性），通过样本自适应残差门控融合，无需 OOD 标注或外部特征库。
12. **`2407.09480v1`** — *Using Artificial Intelligence to Unlock Crowdfunding Success for Small Businesses* (Ye et al., 2024) `[rel6 prac7 rig8]`  
    验证了“预测筹款结果 → 归因定位 Top-3 最具杠杆的可修改缺陷 → 发布前定点优化”闭环的显著转化提升（虽原文用 LLM 改文本，但其“Top-3 缺陷定点提升”范式可直接零成本迁移至视觉诊断与修复）。

---

### 3. Prior-Art Pitfalls（从 12 篇论文局限中提炼的 6 条必避陷阱）

1. **陷阱 1（来自 `2309.02322v1`）**：在多轮动态分发中，只用静态一次性权重加权无法阻止长期马太效应积累！→ **对策**：在 Notebook 模拟中显式对比静态权重与跨轮动态曝光赤字补偿。
2. **陷阱 2（来自 `2004.03015v1`）**：简单把宠物照片直接硬压成 `224×224` 正方形会扭曲构图与五官比例，拉低美学评估准确性！→ **对策**：采用**保持纵横比的 Letterbox 缩放**，并将 `[aspect_ratio, log_resolution, center_offset]` 显式注入多任务预测头（避开 AFDC 复杂算子对 WASM 的不兼容）。
3. **陷阱 3（来自 `1712.09048v2`）**：纯裁剪（Bounding-Box Cropping）永远修不好保留区域内部的杂乱铁笼、暗光背景或穿帮杂物！→ **对策**：将裁剪升级为 **“显著性智能构图 + `u2netp` 神经抠图 + 本地影棚柔焦/色卡重塑”** 联合管线。
4. **陷阱 4（来自 `2610.26323v1`）**：单信号 OOD（只靠 SoftMax 最大概率或单个 Energy 阈值）容易被网图/玩偶/模糊图击穿；但全量对每张图做多路边界探针又会拖慢浏览器端延迟！→ **对策**：采用 **DisMax 单次前向主闸门 + 仅对临界能量区触发 1 次水平翻转变换一致性复检（Borderline TriScore Gate）**，兼顾 90% 正常图的零额外延迟与边界样本的高鲁棒性。
5. **陷阱 5（来自 `2211.01154v1` & `2206.08495v5`）**：任何依赖“全量历史用户交互梯度”或“中心化离线求解器”的去偏算法，在匿名无状态浏览器冷启动上传场景都会直接崩溃！→ **对策**：放弃重型离线求解器，采用浏览器端可 1 ms 执行的**随机期望曝光采样策略（Plackett-Luce / Gumbel-Top-K）**。
6. **陷阱 6（来自 `2309.02861v1` & `1911.10492v1`）**：浏览器内不能为候选裁剪框重复跑 20 次视觉主干；且小主干微调不当容易导致特征退化！→ **对策**：候选框筛选阶段**零重复跑主干**，直接复用单次 `u2netp` 显著性图 + 相对构图坐标权重打分，仅对最终生成的影棚图再跑 **1 次** 视觉主干验证 Before→After 增益。

---

### 4. **THE PATH（收敛后的唯一前沿核心架构方案）**

> **核心定位**：**「单主干 DisMax 多任务视觉引擎 + 单次前向显著性构图影棚重塑 + 期望曝光随机/动态混合双胞胎路由 + Top-3 缺陷自动修复闭环」**

* **实现骨架（Implementation Sketch）**：
  1. **统一紧凑视觉主干（~5–8 MB INT8 ONNX）**：基于 Apache-2.0 `MobileNetV3-Large`（或 `ConvNeXt-Tiny`），采用 **保持纵横比 Letterbox 输入 + 显式几何元特征**，挂载四个超轻量共享头：① **Learnable-Query / 池化多任务头**（`Pawpularity` BCE Loss 回归 + 12 维构图标签，借鉴 `2309.02861v1`）；② **DisMax 原型距离头**（区分猫/狗并输出校准置信度与复合 OOD 分，借鉴 `2205.05874v5`）；③ **128 维 L2 归一化视觉双胞胎嵌入**（兼作盗图近重复检索）。对 DisMax 落在灰色临界区的图片，按需触发 **1 次水平翻转变换一致性校验（轻量版 TriScore，借鉴 `2610.26323v1`）**，零额外模型拦截非宠/玩偶/异常上传。
  2. **单次前向智能构图 + 影棚重塑（< 500 ms 浏览器端）**：用 4.6 MB `u2netp.onnx` 提取宠物前景 Alpha 掩码与显著性重心，借鉴 `1911.10492v1` 的构图相对坐标加权思想，结合 `smartcrop.js` 在单张显著性图上毫秒级选出最佳 4:5 杂志封面/1:1 头像裁剪框；再用本地 Canvas 2D 合成纯色/柔焦影棚大片与透明贴纸，并参考 `2407.09480v1` 只向救助人输出 **Top-3 最具杠杆的可操作改进项**，最后用视觉主干对成品复测 **Before → After 真实 Pawpularity 增益**。
  3. **公平期望曝光双胞胎路由（Notebook 4 组严密消融）**：基于严格 5 折 `StratifiedGroupKFold(RescuerID)` + Isotonic 校准后的 `P(AdoptionSpeed == 4)`，对检索出的 Top-K 视觉相似候选流浪宠，采用 **Plackett-Luce 随机期望曝光采样（借鉴 `2205.00048v1`）**，并在接入轻量账本计数时叠加 **跨轮累计曝光赤字补偿（借鉴 `2309.02322v1`）**，在 Notebook 中用蒙特卡洛仿真对比 4 种策略的 **基尼系数（Gini）、长滞留覆盖率与平均视觉相似度**（以 `2504.04752v3` 的曝光-流行度相关性作为审计指标）。
* **核心文献引用角色**：
  * 主机制：`2205.05874v5`（DisMax 单主干校准+OOD）、`2205.00048v1`（随机期望曝光公平）、`1911.10492v1`（单次前向显著性构图评分）、`2309.02861v1`（共享主干可学习美学查询）
  * 支撑与增强：`2610.26323v1`（TriScore 临界翻转一致性复检）、`2309.02322v1`（动态跨轮累计曝光赤字）、`2504.04752v3`（流行度偏差与校准审计）、`2407.09480v1`（Top-3 高杠杆缺陷修复范式）
  * 避坑依据：`2004.03015v1`（防纵横比拉伸失真）、`1712.09048v2`（纯裁剪无法修复背景杂乱）
* **第一步具体动作（First Concrete Step）**：拉取 PetFinder 双数据集，在隔离数据目录下跑通 5 折 `StratifiedGroupKFold(RescuerID)` 数据切分与泄漏量化基线，并核验本地 RTX 4060 训练 `MobileNetV3-Large + DisMax + BCE Pawpularity` 单主干导出 INT8 ONNX 后的体积（目标 < 8 MB）与推理一致性。
* **核心承重风险（Load-Bearing Risk）**：INT8 量化后的轻量 `u2netp` 与 `MobileNetV3` 在暗毛黑猫/铁笼强遮挡照片上的抠图边缘毛刺，可能导致个别案例“影棚重塑后”的 Pawpularity 分数不升反降。**工程兜底**：系统自动对比 `Score_after vs Score_before`，当抠图置信度低或复测增益 ≤ 0 时自动回退为“智能构图+柔和光影微调（不强行换背景）”，并在 Notebook 误差分析中诚实披露该失败模式！
* **何时应推翻该推荐（Failure Conditions — 来自 `Advise Project Approach`）**：
  1. 若在 PetFinder 验证集上，`MobileNetV3-Large` 多任务模型的 Pawpularity RMSE 显著落后于 `ConvNeXt-Tiny` 超过 `0.5` 以上且 `ConvNeXt-Tiny INT8` 仍可压在 `< 15 MB` 内，则果断升级主干为 `ConvNeXt-Tiny`；
  2. 若 `u2netp` 在暗毛/复杂笼拍上的前景分割失败率 > 20%，则改为引入原版纯 MIT `BiRefNet` 轻量化蒸馏或默认“智能构图+景深虚化渐进模式”，绝不强行展示锯齿抠图。

### 5. 未采用替代方案（Alternates Considered, Not Chosen）
* **纯离线梯度去偏 / 集中式分配（`2211.01154v1`、`2206.08495v5`）**：强依赖历史交互日志或中心化求解，违背零服务器成本与匿名上传即用约束。
* **原生 AFDC 分数空洞卷积（`2004.03015v1`）**：自定义分数空洞采样算子在 `onnxruntime-web` WASM/WebGPU 上兼容性差、延迟高，改用 Letterbox + 显式几何特征性价比远更高。
* **云端 LLM 文案改写（`2407.09480v1` 原文后半段）**：产生持续 Token 费用并破坏 10% 成本分与 `Budget Deployment Award` 竞争力。

### 6. 开放审查议题（Open Thread — 阶段 2 建模必答）
> **待验证关键问题**：当宠物主上传自家宠物的精美照片时，若 `Sim(视觉相似度)` 与 `LongStayRisk(长滞留风险)` 存在强负相关（最难领养的流浪宠往往拍照最差、视觉向量距离更远），我们的随机期望曝光温度系数 $\tau$ 与风险权重 $\beta$ 的**帕累托最优拐点**在哪里？—— 这将成为我们 Kaggle Notebook 中最具含金量的核心实验曲线！

---

## 四、后续全自动开发的“智能化双引擎协作纪律”

在接下来的阶段 1–5 开发中，AGY 将自动遵循这套整合后的双引擎规范：
1. **90% 工程任务**：直接复用上述 MIT/Apache-2.0 成熟轮子，所有引入依赖自动记录进 `THIRD_PARTY_LICENSES.md`，每次架构改动对照 Cloudflare 25 MiB / 100k req 真实硬配额自检。
2. **10% 前沿算法验证**：每完成一项关键建模（滞留校准、DisMax OOD、影棚自动重塑增益、随机期望曝光路由），均输出**诚实消融表 + 失败边界分析 + Python↔Browser 数值一致性自动单测**；若遇到预期之外的算法瓶颈，再次触发 `neuroarxiv` 独立子 Agent 论文核查，绝不盲目魔改。
