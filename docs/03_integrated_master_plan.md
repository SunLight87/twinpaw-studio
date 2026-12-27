# TwinPaw Studio 初步整合方案总蓝图（PetFinder.my - AI Fur Good）

> **编制日期**：2026-12-27 ｜ **截止日期**：2027-02-28 23:59 UTC（北京时间 2027-03-01 07:59）  
> **作战模式**：单人参赛 + 全流程 AI 研发与自动化验证（本地 RTX 4060 8 GB + Kaggle 复现 + 静态零成本部署）  
> **奖项冲刺目标**：**Main Track（\$20,000 / \$10,000 / \$5,000）** + **Budget Deployment Award（\$5,000）** + **Premium Feature Award（\$5,000）**（官方确认主赛道与专项奖可叠加兼得）

---

## 一、项目总览与核心破局定位

### 1. 一句话定位
**TwinPaw Studio** 是一个 **100% 浏览器端零服务器推理成本（\$0 推理费）** 的双边 AI 宠物数字筹款系统：
* **面向 C 端千万宠物主**：把日常修图、做透明聊天贴纸、晒宠的消费冲动，转化为 **RM 10（约 \$2.50，Demo 中模拟结账）** 的高清数字纪念包微付费，资金通过**公平期望曝光算法**自动流向一只与自家毛孩“长相最像且最难被领养”的**流浪双胞胎（Rescue Twin）**。
* **面向 B 端 28,000 名救助人与收容所**：免费开放同一套浏览器端视觉引擎，**一键将杂乱笼拍重塑为影棚级领养大片**并现场量化展示吸睛度增益，同时提供防泄漏校准后的长滞留风险预警、微额照护包定价与一行 `<script>` 可嵌入 PetFinder.my 详情页的轻量化插件。

### 2. 系统全链路闭环架构

```mermaid
flowchart LR
    U1["C 端宠物主上传自家宠物照"] --> GATE["端侧三层风控闸门 (DisMax OOD + 临界 TriScore + dHash查重)"]
    U2["B 端救助人上传待领养笼拍照与档案"] --> GATE
    GATE -->|"非宠 / 异常盗图拦截"| REJ["本地拦截与风险分诊队列"]
    GATE -->|"合法猫/狗图片"| VIS["单主干多任务 ONNX (Pawpularity BCE + 12构图 + 128维向量)"]
    GATE --> SEG["u2netp.onnx 4.6MB 前景抠图与显著性图"]
    VIS --> STUDIO["单次前向智能构图 + Canvas 影棚重塑 + 增益复测"]
    SEG --> STUDIO
    VIS --> TWIN["128维视觉检索 x 校准滞留风险 x 期望曝光随机采样"]
    TAB["LightGBM + TF-IDF Ridge 端侧滞留模型 (StratifiedGroupKFold)"] --> TWIN
    STUDIO -->|"C 端 \$2.50 模拟解锁"| PACK["高清杂志封面 + 透明贴纸 PNG + 双宠公益纪念卡"]
    TWIN --> PACK
    STUDIO -->|"B 端 100% 免费"| RESCUE["笼拍变棚拍成品 + Top-3 改进项 + 微额筹款卡与插件"]
    PACK --> LEDGER["透明资金分账模拟账本 (PetFinder.my / 收容所 / 救助人)"]
```

### 3. 100 分评审细则精准对标矩阵

| 评分维度（权重） | 满分区间核心诉求 | 本方案硬核抓手 | 目标分 |
| :--- | :--- | :--- | :---: |
| **Data Science & Modeling（30%）** | ML 真正解决核心问题、防泄漏验证、合理消融、诚实误差分析 | 官方双数据集深度联合；5 折 `StratifiedGroupKFold(RescuerID)` 泄漏对比与 5 档消融；DisMax + TriScore 单主干 OOD；自动影棚重塑反事实增益 95% CI；4 组公平路由基尼系数仿真 | **4 / 4（30）** |
| **Impact & Viability（30%）** | 真能筹到钱、打破捐助疲劳、清晰资金路径、防刷防滥用 | C 端真实数字商品微付费（杂志封面/贴纸/纪念卡）+ 镜像双胞胎共情 + 具象微额单元；B 端免费提效 + 嵌入式插件；定量 ML 三层防刷（OOD + 近重复查重 + 异常风控） | **4 / 4（30）** |
| **Functionality & UX（20%）** | 全新输入稳定可用、与 Notebook 干净衔接、边界不崩 | 100% 端侧即时推理（任何新图 2 秒出结果）；Python↔JS 数值一致性 `<1e-6` 自动校验；内置 `/judges` 一键验收面板与失败自动回退机制 | **4 / 4（20）** |
| **Operating Cost & Margin（10%）** | 托管与推理成本极低，每千人成本 vs 筹款额清晰可信 | 端侧推理 **\$0.00** + Cloudflare Pages 静态托管 **\$0.00**（全模型严格 `< 25 MiB` 单文件硬限），保守情境下成本占比 `< 0.05%` | **4 / 4（10）** |
| **Writeup & Demo Video（10%）** | ≤1500 词清晰坦诚 + ≤3 分钟直观展示活系统（决定 Top 100 初筛） | 视频前 20 秒直击笼拍变棚拍真机效果，中段展示新图实测 + 防刷拦截 + 双胞胎结账，尾段亮出消融曲线与成本账单 | **4 / 4（10）** |

---

## 二、外部调研成果的系统性提炼与融合

本方案系统吸收了四类一手调研证据（详见 [01_case_and_tech_research.md](file:///d:/bisai/petfinder/docs/01_case_and_tech_research.md) 与 [02_architecture_90_10_neuroarxiv.md](file:///d:/bisai/petfinder/docs/02_architecture_90_10_neuroarxiv.md)）：

### 1. 全球公益筹款案例与行为心理学精华
* **Humane Society of Utah（收容所棚拍）**：把杂乱笼拍升级为干净棚拍肖像，直接拉升关注与领养率 → **改造为浏览器端零成本自动影棚重塑**。
* **Poorly Drawn Pets（晒图消费裂变）**：让宠物主为自家宠物付费买有趣数字作品，自然晒图引流 → **改造为 \$2.50 即时交付的杂志封面 + 聊天透明贴纸 PNG + 公益纪念卡**。
* **Pedigree “Doggelganger” + 可识别受害者效应（IVE, Small et al. 2007）+ 单位锚定（Unit Asking）**：单只具名、与自家毛孩长得像的流浪宠 + 具象低痛感单元（RM 10 = 3 天口粮 / 1 剂驱虫） → **改造为公平期望曝光驱动的“流浪双胞胎”微捐闭环**。

### 2. 本届强竞品“吸收 + 超越”对照
* **从 `FurFrame` 吸收**：端侧 `onnxruntime-web` 多模型路线、清晰的“真实推理 vs 模拟支付”状态标识、Cloudflare Turnstile 与专设 `/judges` 评委快速验收页。
* **从 `PawFund Pulse` 吸收**：5 折 `StratifiedGroupKFold(RescuerID)` 防泄漏协议、5 档模型消融梯队、Platt/Isotonic 概率校准、Python↔JS 比特级一致性测试脚本、一行 `<script>` 嵌入式 `widget.js`。
* **实现降维超越的 4 大突破**：
  1. 从“只会批评重拍”升级为 **现场抠图重塑 + 二次打分量化增益**；
  2. 从“传统公益索捐”升级为 **C 端真消费数字包 + 视觉流浪双胞胎匹配**；
  3. 从“静态单轮权重”升级为 **arXiv 论文支撑的随机期望曝光 + 动态累计曝光赤字公平路由**；
  4. 从“仅表单规则防刷”升级为 **DisMax + TriScore OOD + dHash/向量盗图查重 + 异常救助风控的定量 ML 评测体系**。

### 3. 借鉴 `Advise Project Approach` 的 90/10 工程复用与配额纪律
* **90% 常规需求坚决复用成熟商用合规组件**（Vite + React + Tailwind、`onnxruntime-web`、`u2netp.onnx`、`smartcrop.js`、Canvas 2D、`LightGBM` + `m2cgen`、Cloudflare Pages/Turnstile），把单人算力与精力全部聚焦在 **10% 决定胜负的差异化算法与体验**上。
* **全链路硬配额前置校验（2026-12-27 核验 `developers.cloudflare.com`）**：提前锁定 Cloudflare Pages **25 MiB 单文件上限**、Workers **10 万次/天**、D1 **500 万行读 / 10 万行写 / 500 MB 单库**，确保单个模型文件严控在 `< 12 MB`，永不触发上线部署阻断。
* **明确 Failure Conditions（推翻触发条件）**：事先约定主干替换与抠图失败回退阈值，不做盲目硬撑。

### 4. 借鉴 `NeuroArxiv` 的 12 篇真实论文隔离精读收敛成果（THE PATH）
通过串行抓取 arXiv 官方 API 并派发 **12 个严格隔离并行子 Agent** 精读，直接将以下 8 篇论文机制落入核心代码，并规避 6 条先验研究陷阱：
* **视觉主干与美学评估**：`2309.02861v1`（共享主干可学习美学查询头）+ 往届 Pawpularity 冠军 **BCE Loss** + `2004.03015v1`（Letterbox 保持原图纵横比 + 显式几何特征，避免正方形硬拉伸破坏构图）。
* **自动构图与影棚重塑**：`1911.10492v1`（单次前向共享显著性图相对坐标评分，零重复跑主干）+ `1712.09048v2`（补齐纯裁剪修不好铁笼背景的缺陷，结合 `u2netp` 抠图重塑）+ `2407.09480v1`（只向救助人聚焦 Top-3 最高杠杆可修改缺陷）。
* **零额外模型校准与 OOD 拦截**：`2205.05874v5`（**DisMax 原型距离头**，零额外延迟同时提升分类、校准与 OOD）+ `2610.26323v1`（**2026 年 TriScore**，仅对临界能量区触发 1 次水平翻转一致性复检）。
* **反马太效应公平路由**：`2205.00048v1`（无状态 **Plackett-Luce 随机期望曝光采样**）+ `2309.02322v1`（动态跨轮累计曝光赤字补偿）+ `2504.04752v3`（曝光-流行度相关性与校准偏差审计指标）。

---

## 三、产品功能与用户体验完整设计

系统由 **4 个统一风格的视图/模块** 构成，移动端与桌面端全响应式适配：

### 模块 1：C 端「宠物影棚 & 流浪双胞胎助养」（默认首页，主筹款引擎）
1. **极速上传与端侧安检（< 1.5 秒）**：支持拖拽/拍照上传任意新照片（内置 4 张 CC0 示例宠物图供未带图访客一键试玩）；端侧立刻运行 DisMax OOD 检测——若上传发票、风景、人脸等非猫狗图片，优雅拦截并解释置信度与能量分。
2. **智能影棚重塑 + 实时量化对比**：
   * 展示原图的 **12 维构图体检条**与原始 Pawpularity 分数；
   * `u2netp` 抠图 + 显著性黄金裁切 + 4 套影棚风格一键切换（*暖杏杂志封面 / 柔焦日光棚 / 极简奶油白 / 透明聊天贴纸*）；
   * **交互式 Before / After 拖拽对比滑块** + 二次视觉主干复测显示的 **实测吸睛度增益（例如 `39 → 66, +27 pts`）**；若遇极暗黑猫等低置信抠图样本导致增益 ≤ 0，自动切换为“安全智能构图 + 光影微调”模式，绝不输出锯齿丑图。
3. **“流浪双胞胎”精准匹配卡片**：
   * 左侧展示用户自家毛孩的精修预览，右侧展示算法匹配到的**高滞留风险流浪双胞胎**（显示视觉相似度百分比、校准后的“等待超过 100 天风险”、所需具象照护单元如 `RM 10 = 3 天口粮与驱虫`、以及所在马来西亚州属/收容所标注，清晰注明数据来源 PetFinder.my 且不开放原图下载）。
4. **\$2.50（RM 10）沙盒微捐结账与 3 件套即时下载**：
   * 顶部与结账框明确标注 **Simulated Sandbox Checkout（无真实扣款）**，提供模拟 TNG eWallet / FPX / 测试卡号 `4242 4242 4242 4242` 与可选 `+RM 2` PetFinder.my 平台维护小费；
   * 结账完成后，**立刻在本地浏览器导出用户自己上传照片的高清无水印 3 件套**：① 4:5 杂志封面 PNG；② 背景全透明的聊天表情贴纸 PNG；③ 双宠同框公益分享卡 PNG（仅含用户宠物高清图 + 流浪双胞胎信息卡片与溯源二维码占位，严格遵守零 PetFinder 原图下载合规红线）。

### 模块 2：B 端「救助人免费提效 & 筹款配置工作台」（`/rescuer`）
* **多图一键选封面 & 笼拍变棚拍（100% 免费）**：救助人一次拖入 1–6 张待领养照片，自动按 Pawpularity 排序选出主图，对低分笼拍提供一键影棚升级，并只列出 **Top-3 最具杠杆改进项**（如“裁剪杂乱背景预计 +12 分”“提亮眼部曝光预计 +6 分”）。
* **滞留风险诊断 + 自动化微目标定价**：填写宠物品种、月龄、疫苗/驱虫/绝育/健康状态与简短描述 → 端侧 0 ms 运行 LightGBM + TF-IDF Ridge + Isotonic 校准模型，输出 `P(滞留>100天)`、风险分档、**What-If 交互模拟**（如勾选“已完成绝育/补充 3 张清晰照”实时查看风险下降）以及推荐分阶段筹款微目标（驱虫 RM 20 / 疫苗 RM 50 / 绝育 RM 120）。
* **异常防骗捐自检**：自动执行 dHash + 128 维向量查重（拦截重复搬运照片）与目标金额偏离度检测，正常申请秒过，高危申请标记进入平台人工复核队列。

### 模块 3：PetFinder.my 嵌入式轻插件演示页（`/widget-demo`）
* 在完全独立构建的本地模拟领养详情页中（零爬取线上站点），直观演示仅需一行代码 `<script src=".../twinpaw-widget.js" data-pet-id="..."></script>` 即可挂载到 PetFinder.my 任意待领养宠物页侧栏：当普通用户浏览这只滞留多日的流浪猫但暂时无法领养时，点击侧栏即可“上传自家毛孩生成贴纸，顺手请它吃 3 天粮”。

### 模块 4：评委 3 分钟速测台（`/judges`）与透明数据科学审计页（`/validation`）
* **`/judges` 评委专用页**：无需登录，提供 5 个一键验收快捷按钮——① 测试正常狗照片影棚升级；② 测试暗光杂乱笼拍猫升级；③ **一键测试非宠 OOD 拦截**；④ **一键测试裁剪盗图查重拦截**；⑤ **一键运行浏览器 vs Python 基准推理一致性校验**，并直达成本账单与模拟结账测试卡号。
* **`/validation` 科学审计页**：可视化呈现 Kaggle Notebook 导出的真实离线评测结果（泄漏对比、5 档消融、校准曲线、影棚增益分布、公平路由基尼系数下降曲线、单位经济敏感性矩阵）。

### 端侧零服务器推理与结账时序流

```mermaid
sequenceDiagram
    participant User as 用户/评委浏览器
    participant ORT as 端侧 ONNX/JS 引擎 (0云成本)
    participant Canvas as 本地 Canvas 2D 影棚
    participant Index as 静态双胞胎向量索引 (<200KB)
    participant Edge as 可选模拟账本 (本地/Cloudflare D1)

    User->>ORT: 上传任意全新宠物照片 (图片不离设备)
    ORT->>ORT: 1. DisMax 原型头检测猫/狗 + OOD 能量分
    Note over ORT: 仅对临界能量样本触发 1 次水平翻转 TriScore 复检
    ORT->>ORT: 2. 一次前向产出 Pawpularity + 12 构图 + 128维向量 + dHash
    ORT->>ORT: 3. u2netp.onnx 提取宠物 Alpha 掩码与显著性重心
    ORT->>Canvas: 4. 单张显著性图选最优裁切框 + 合成影棚/透明贴纸
    Canvas->>ORT: 5. 对影棚成品复测 1 次 Pawpularity (验证真实增益)
    ORT->>Index: 6. 余弦相似度检索 Top-K 视觉双胞胎 + 期望曝光随机采样
    Index-->>User: 展示 Before/After 增益 + 流浪双胞胎 + 具象微捐单元
    User->>Edge: 点击 RM 10 模拟解锁 (Turnstile / 防刷校验)
    Edge-->>User: 写入模拟分账记录 + 解锁本地高清 3 件套 PNG 下载
```

---

## 四、核心 AI 模型与数据科学实验设计（严格对齐 30% DS 权重）

所有特征均 100% 自包含、**零依赖数据集内预计算的 Google Cloud Vision / Natural Language JSON**，确保任意全新宠物输入均可端侧零成本跑通：

| 模型 / 算法模块 | 训练数据与切分协议 | 架构与核心创新 | 离线验证指标与误差分析 | 端侧导出形式与目标体积 |
| :--- | :--- | :--- | :--- | :--- |
| **M1：统一多任务视觉主干** | `Pawpularity` (9,912 图 + 12 标签) + `Adoption` 物种标签 + CC0 非宠负样本（仅用于 OOD 评测，不泄漏训练） | `MobileNetV3-Large`（对比 `ConvNeXt-Tiny` 消融）；Letterbox + 几何特征；4 路轻量头：**BCE Pawpularity** + **12 构图 BCE** + **DisMax 猫/狗原型头** + **128 维 L2 嵌入**；临界区加 1 次水平翻转 TriScore | 5 折分层 CV：Pawpularity RMSE / SRCC、12 标签平均 AUC、猫狗准确率、**OOD 非宠 AUROC / FPR@95TPR**（对比 SoftMax vs Energy vs DisMax vs DisMax+TriScore） | 单文件 INT8 ONNX，目标 **`5–10 MB`**（硬上限 `< 15 MB`） |
| **M2：单次前向智能构图与影棚重塑** | 预训练 `u2netp` (Apache-2.0) + `Pawpularity` 验证集反事实评测 | 一次前向算前景 Alpha 掩码与显著性重心，单张图结合相对三分法则坐标权重 + `smartcrop.js` 选框，本地 Canvas 柔焦/换底，增益 ≤ 0 自动回退 | 在验证集 1,000+ 张低分图上批量运行自动重塑，汇报 **Before→After 预测分均值增益与 200 次 Bootstrap 95% CI**，诚实拆解暗毛/笼网/多宠失败案例 | `u2netp` FP32 **`4.6 MB`**（尝试 INT8 压至 `~2 MB` 并验收边缘质量） |
| **M3：校准长滞留风险与照护定价模型** | `Adoption Prediction` (14,993 条档案)；**严格 5 折 `StratifiedGroupKFold(RescuerID)`** | 5 档严格消融：`DummyPrior` → `Logistic/Ridge` → `LightGBM 表格` → `LightGBM + 折内 TF-IDF SVD 文本` → `多模态融合(+M1开源图像向量)`；折内安全救助人统计；**Out-of-Fold Isotonic / Platt 校准** | 显式量化对比 **RandomKFold vs GroupKFold 泄漏差值**；汇报 AUC、LogLoss、QWK、**Brier Score & ECE 可靠性曲线**；导出校验 Python↔JS 最大误差 `< 1e-6` | `m2cgen` 紧凑纯 JS 树 + JSON 校准表与词表，合计 **`< 40 KB`**（0 ms 推理） |
| **M4：公平期望曝光路由与反作弊仿真** | 验证集宠物池 + 合成多轮捐助流量 + 合成盗图（裁切/调色/翻转）与异常救助攻击集 | 对比 4 种路由：**① 贪心相似度 Argmax** → **② 静态长滞留加权** → **③ Plackett-Luce 随机期望曝光** → **④ 动态累计曝光赤字补偿**；三层反作弊（OOD + dHash/128-d 向量近重复 + Isolation Forest 异常救助分诊） | 汇报 **资金基尼系数（Gini）**、长滞留群体曝光占比、曝光-流行度相关性、**视觉相似度 vs 公平性帕累托曲线**；盗图查重 Recall@FPR=1% 与异常救助 Precision@K | 紧凑量化向量索引 **`< 200 KB`** + 路由/dHash 纯 JS **`< 8 KB`** |

> **总静态模型资产体积**：`~10–15 MB`（首次加载后由浏览器 CacheStorage / IndexedDB 永久缓存，后续秒开；**每个单文件严格低于 Cloudflare Pages 的 `25 MiB` 硬上限**）。

---

## 五、结合现有 AI 代码工具的全自动研发与交付流水线

针对你**“单人参赛 + 全部由 AGY 或其他 AI 软件完成”**的模式，我们把本机已验证就绪的硬件与已安装 AI 工具编排成一条高度自动化的流水线：

### 1. 本机实测就绪环境与 AI 工具矩阵

| 研发环节 | 选用 AI 工具 / 技能 / 环境 | 负责的具体自动化任务 |
| :--- | :--- | :--- |
| **总控架构、数据科学建模与全栈编码** | **AGY 主 Agent** + 本地 **RTX 4060 Laptop GPU (8 GB)** + Python 3.12 + Node 24 + 已认证 `kaggle` CLI | 自动拉取官方双数据集、跑通 EDA 与 GPU 训练消融、量化导出 INT8 ONNX、编写自动化 Python↔JS 数值一致性单测、开发完整 React/TS 前端与嵌入式 `widget.js` |
| **10% 前沿算法攻坚** | **`neuroarxiv` 工作流 + 并行隔离 `research` 子 Agent** | 凡遇关键算法指标不理想或架构分歧（如量化掉点、抠图回退阈值、公平采样帕累托调优），自动查真实 arXiv 文献并隔离精读收敛 |
| **90% 工程规范与成本守门** | **`advise-project-approach` 检查清单** | 每次引入第三方包自动审计许可证（禁 CC BY-NC / GPL / AGPL）与 Cloudflare 25 MiB / 100k 配额硬限制 |
| **消费级高审美 UI 设计** | 本机已安装前端设计技能（**`hallmark` / `gemini-frontend-design`**） | 彻底避免“简陋 AI 后台模板感”，把 TwinPaw Studio 做成温暖、克制、有摄影画册质感的消费级产品，让评委打开第一秒就有好感 |
| **全链路真机交互与视觉自测** | **`ego-browser` + `chrome-devtools` MCP** | 自动启动本地与线上站点，真实上传猫/狗/笼拍/非宠/盗图样本，抓控制台零报错、检验 Canvas 渲染与贴纸透明通道、回归测试 `/judges` 与 `/widget-demo` |
| **≤3 分钟高转化演示视频制作** | 自动化录屏脚本 + 本机已安装配音工具（**`matrix-tts` / `u2-tts-pro`**）+ **`video-qa-microscope-lite`** 音画体检 | 自动生成分镜脚本与自然英文旁白、录制 1080p 流畅真机演示、FFmpeg 音画合成与切镜/音量体检，确保顺利杀入 **Top 100 视频初筛** |
| **可解释性伴随交付** | AGY 每阶段自动生成 1 页纸中文**“答辩级原理速览卡”** | 满足官方 FAQ 对“使用 AI 编程须能清晰解释代码与逻辑”的复核要求 |

### 2. 标准工程目录结构（`d:\bisai\petfinder\`）

```text
d:\bisai\petfinder\
├── docs\
│   ├── 01_case_and_tech_research.md          # 案例、竞品与许可证调研（已完成）
│   ├── 02_architecture_90_10_neuroarxiv.md   # 90/10 架构与 12 篇论文精读报告（已完成）
│   ├── 03_integrated_master_plan.md          # 本初步整合方案总蓝图（唯一施工依据）
│   ├── THIRD_PARTY_LICENSES.md               # 全依赖商用开源许可台账（自动维护）
│   ├── writeup_draft_1500w.md                # ≤1500 词 Kaggle Writeup 终稿
│   ├── video_storyboard_3min.md              # ≤3 分钟演示视频逐秒脚本
│   └── explainer_cheat_sheet_zh.md           # 赛后答辩级中文原理速览卡
├── data\                                     # [STRICT .gitignore] 官方 Kaggle 双数据集，绝不入库！
├── ml\
│   ├── 01_eda_and_splits.py                  # 双数据集 EDA + 5 折 StratifiedGroupKFold(RescuerID)
│   ├── 02_train_adoption_tabular.py          # 5 档消融 + 概率校准 + m2cgen/JSON 导出
│   ├── 03_train_vision_multitask.py          # MobileNetV3/ConvNeXt + BCE + DisMax 训练与 INT8 ONNX 导出
│   ├── 04_eval_studio_uplift_and_ood.py      # u2netp 自动影棚反事实增益 + DisMax/TriScore OOD + 盗图查重评测
│   ├── 05_simulate_fair_routing_and_econ.py  # 4 组公平路由基尼仿真 + 单位经济敏感性测算
│   └── export_artifacts.py                   # 汇总导出前端模型、索引与 validation_metrics.json
├── notebooks\
│   └── twinpaw_studio_end_to_end.ipynb       # 干净可一键 Run All 的 Kaggle 公开复现 Notebook
├── web\                                      # Vite + React + TypeScript + Tailwind 静态应用
│   ├── public\models\                        # INT8 ONNX 模型 + 紧凑树模型 + 双胞胎向量索引（每文件 <15MB）
│   ├── public\samples\                       # CC0 / 合成示例宠物图 + 1 张 CC0 非宠 OOD 测试图
│   ├── src\engine\                           # onnxruntime-web 封装、u2netp 抠图、smartcrop、Canvas 影棚、dHash、公平采样
│   ├── src\pages\                            # Home (C端影棚)、Rescuer (B端工作台)、WidgetDemo、Judges、Validation
│   └── widget\twinpaw-widget.ts              # 独立打包为一行 <script> 可嵌入的 PetFinder 轻插件
├── tests\
│   ├── test_parity_py_vs_js.mjs              # Python ↔ Browser 推理精度一致性单测（<1e-6）
│   └── test_e2e_smoke.mjs                    # 端到端新图上传 / OOD / 查重 / 模拟结账回归测试
├── LICENSE                                   # MIT License（OSI 商用兼容）
└── .gitignore                                # 严格屏蔽 data/、原始图片、缓存与凭据
```

---

## 六、商业闭环、单位经济测算与合规红线守门

### 1. 清晰透明的资金路径（回答评委最核心的 “Who pays & how money reaches animals?”）
* **谁付钱**：普通宠物主（为自家毛孩解锁 RM 10 / \$2.50 的高清杂志封面 + 透明聊天贴纸 PNG + 双宠公益纪念卡，可选追加 RM 2 平台运维小费）。
* **怎么分账（Demo 全程标注 Simulated / Sandbox）**：
  * 扣除标准第三方支付通道费（按马来西亚本地 FPX / eWallet 约 1.5%–2.5%，或国际卡 2.9% + \$0.30 估算）；
  * 净额按透明规则分配：**85% 定向流向所匹配流浪双胞胎所属收容所/救助人（优先以透明具象照护单元或合作诊所/门店数字抵用额度核销，零实物物流）+ 15%（含可选小费）支持 PetFinder.my 非营利基础设施运维**（具体比例由部署方灵活配置）。

### 2. 每 1,000 月活用户（MAU）单位经济预估（初步模型，阶段 2 将在 Notebook 中跑完整敏感性仿真）

| 场景假设（每 1,000 MAU / 月） | 免费修图体验率 | 付费解锁转化率（客单价 \$2.50） | 预计月总筹款额 | 月云端托管与 AI 推理成本 | 支付通道费（按 3% 估算） | **净到达动保资金** | **AI/托管成本占比** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **保守场景（Conservative）** | 60% | 2.0%（20 单） | **\$50.00** | **\$0.00–\$0.20** | \$1.50 | **\$48.30** | **< 0.40%** |
| **基准场景（Base）** | 70% | 5.0%（50 单） | **\$125.00** | **\$0.00–\$0.20** | \$3.75 | **\$121.05** | **< 0.16%** |
| **乐观场景（Optimistic）** | 80% | 10.0%（100 单） | **\$250.00** | **\$0.00–\$0.50** | \$7.50 | **\$242.00** | **< 0.20%** |

> 相比使用云端视觉大模型（如每张图 \$0.01–\$0.05 API 成本，1,000 名免费用户上传 3 次即烧掉 \$30–\$150、保守场景直接亏损），**TwinPaw Studio 哪怕在 1% 极低转化率下依然保持 >96% 净筹款毛利率**。

### 3. 6 条一票否决合规红线（自动门禁）
1. **100% 商用开源许可**：仅用 MIT / Apache-2.0 / BSD-3-Clause；**绝对禁用** `RMBG` (CC BY-NC)、`@imgly/background-removal` (AGPL)、`aetilius/pHash` (GPL)、以及任何 `CC BY-NC` 外部数据集。
2. **零爬取线上站点**：全仓禁止出现对 `petfinder.my` 生产域名的任何 HTTP 请求。
3. **零原始数据再分发**：`data/` 强制 `.gitignore`；Web 应用不提供任何官方原图下载（用户下载的贴纸/封面 100% 源自用户自己上传或 CC0 图）；少量展示样本清晰标注来源 PetFinder.my。
4. **纯数字筹款**：零实物商品、仓储与物流；支持宠物店/诊所数字抵用凭证概念。
5. **零云端密钥暴露**：所有绑定 Writeup 的 Notebook 赛后会自动公开，绝不写入任何密钥或 Token。
6. **支付全透明模拟**：所有结账界面显式标明 Sandbox / Simulated。

---

## 七、8 周分阶段施工计划（2026-12-27 → 2027-02-28）与极简人工节点

距离截止还有 **9 周（63 天）**，安排 8 周完工 + 留足 1 周缓冲与线上稳定性监控：

| 阶段 | 时间周期 | 核心交付物（由 AGY 自动执行） | 量化验收标准（DoD） | 需你本人介入的动作 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1：数据基座与防泄漏基线** | 第 1 周（12/27–01/03） | 初始化仓库与许可台账；拉取官方双数据集；完成 EDA；跑通 `StratifiedGroupKFold(RescuerID)` 滞留基线与泄漏量化报告 | 零报错跑通；清晰量化 Random vs Group 泄漏差；产出阶段 1 原理速览卡 | **人工节点 ①（当前）**：拍板确认本整合方案即可开干 |
| **Phase 2：前沿模型、消融与 ONNX 导出** | 第 2–3 周（01/04–01/17） | 本地 RTX 4060 训练 M1 多任务+DisMax 视觉主干与 M3 5 档融合模型；验证 M2 `u2netp` 影棚增益 95% CI、OOD AUROC、盗图查重与 M4 公平路由仿真；量化导出 INT8 ONNX & JS 树 | 所有模型单文件 `< 15 MB`；Python↔JS 精度差 `< 1e-6`；OOD 与公平路由消融指标完整落盘 | **人工节点 ②（5 分钟）**：抽查关键指标报表与回退策略是否满意 |
| **Phase 3：高审美全栈 Web App 与插件** | 第 4–5 周（01/18–01/31） | 构建 4 大模块（C 端影棚、B 端工作台、嵌入式 `widget-demo`、`/judges` & `/validation`）；用 `ego-browser` 做全量新图/非宠/盗图自动化回归测试 | 任意新上传猫狗照 `< 2.5s` 出影棚对比与双胞胎；非宠与盗图 100% 触发拦截；零控制台报错 | **人工节点 ③（5 分钟）**：用你自己的电脑/手机上传 2 张图亲自把关视觉质感与流畅度 |
| **Phase 4：Kaggle 复现本与零成本上线** | 第 6 周（02/01–02/07） | 整理端到端可 `Run All` 的 Kaggle 公开 Notebook；完善 GitHub README 与开源协议；打包发布至 Cloudflare Pages | Kaggle 云端环境 `Run All` 全绿；公网 HTTPS 链接在无登录态下畅通秒开 | **人工节点 ④（5 分钟）**：授权/执行 GitHub 推送与 Cloudflare Pages 绑定 |
| **Phase 5：Writeup、3 分钟视频与提前提交** | 第 7–8 周（02/08–02/21） | 撰写 ≤1500 词精准对标 Rubric 的英文 Writeup；用 AI 配音 + 1080p 真机录屏合成 ≤3 分钟演示视频并做 FFmpeg 体检；提前 7 天首次提交 | Writeup 严格 `≤ 1500` 词、视频 `≤ 180s`；前 60 秒完整展示真机新图推理与筹款闭环 | **人工节点 ⑤（5 分钟）**：审阅视频并上传 YouTube，在 Kaggle 页面点击最终 Submit |
| **Buffer：线上稳态巡检** | 第 9 周（02/22–02/28） | 复查讨论区最新规则/FAQ 变动、验证所有外链与模拟结账流程 | 100% 稳定在线，安心进入评审期（至 04/30） | 无需操作（除非规则微调） |

---

## 八、需要你拍板的 2 个轻量确认项

这份整合方案已经完成全部前置论证，开干前只需确认 2 个细节（也可直接回复“按默认开始阶段 1”）：
1. **产品命名**：是否就使用 **TwinPaw Studio**（避开了已公开的 `FurFrame`、`PawFund`、`PawSpark`，且直观传达“影棚 + 流浪双胞胎”双重含义）？
2. **模拟账本形态**：倾向于 **① 100% 纯静态前端 + 浏览器持久化模拟账本（部署零配置、永不触碰 Workers/D1 限额）**，还是 **② 静态前端 + 可选 Cloudflare Workers/D1 真实跨会话模拟账本（免费档内，更能展示动态跨轮累计曝光补偿）**？（*推荐方案 ② 带自动降级回方案 ①：有 D1 时写云端模拟账本，无后端时本地无缝运行，兼得零维护与高技术分*）。
