# PilotBind v2：跨领域前沿技术迁移与研究路线图

> **状态**：基于 `watermark3` v1 真实 SD 2.1 (`512×512`) 实测基线（[sd21_pilot_report.md](../reports/sd21_v1/sd21_pilot_report.md)）整理 · **目标定位**：将扩散防伪水印从“经验启发式嵌入”彻底统一为**精确 $\mathcal{N}(0, I_d)$ 保测度高斯通信信道上的统计估计、稀疏恢复与序贯假设检验框架**，冲击 NeurIPS / ICLR / IEEE S&P / CCS 顶会。

---

## 1. 起点诊断：`PilotBind` v1 实测已证立优势与剩余瓶颈

在零泄露 `cal20 → test20` 真实 SD 2.1 正面对比中，`PilotBind` v1 已经证立核心范式成立：

| 指标 | `tripwire_appD` | `dct_128` (`watermark2`) | **`pilotbind_k1_sscd`** | **`pilotbind_k4_full`** |
| :--- | :---: | :---: | :---: | :---: |
| Pass-1→2 扰动能量 $\|z'-z\|^2$ ↓ | `11,024` | `3,179` | **`1,755`** | **`1,746`** |
| Clean ↑（良性 FFR ↓） | `85.0%` (`15.0%`) | `95.0%` (`5.0%`) | **`100.0%` (`0.0%`)** | **`95.0%` (`5.0%`)** |
| Dist-9 池化 ↑（良性 FFR ↓） | `81.7%` (`8.9%`) | `83.9%` (`6.7%`) | **`87.2%` (`0.6%`)** | `80.6%` (`3.3%`) |
| `AUROC(Dist9 vs 兄弟 Imprint)` ↑ | `0.5528` | `0.8817` | **`0.9333`** | **`0.9361`** |
| 实时 150 步兄弟图 Imprint ↓ | `8/10` (`80%`) | `1/10` (`10%`) | **`0/10` (`0%`)** | **`0/10` (`0%`)** |
| 12.5% 局部篡改盲定位 AUROC ↑ | 不支持 | 不支持 | 不支持 | **`0.793`**（检出 `0.815`） |
| 关 PC 40 步白盒 PGD (`4/8/12`) ↓ | — | `80% / 40% / 30%` | `80% / 40% / 40%` | **`0% / 0% / 0%`**（`0` 越界） |

**v1 暴露的 5 个具体天花板与待解痛点**：
1. **局部定位串扰与分辨率受限**：v1 采用逐格独立匹配滤波，导致其余 3 个全局通道与 15 个完好格全部充当干扰噪声，使 `4×4` 定位 AUROC 停在 `0.793`、Top-2 召回 `42.5%`，难以扩展到 `8×8` / `16×16` 细粒度定位。
2. **`erasing25` 遮挡掉点**：`pilotbind_k4_full` 在 25% 黑色块遮挡下通过率降至 `50%`（vs `k1_sscd 80%`），因死黑块拉低了等权融合中的 `phys_lf`（`0.949 → 0.498`）。
3. **手工频域分段与跨架构泛化**：v1 手工设定 4 档 DCT 径向壳层 `[0, 0.30, 0.45, 0.55]`，既非信息论最优，也未适配现代 **Rectified Flow / DiT（FLUX.1 / SD 3.5）** 的非各向同性 patch-token 潜空间，且缺少对轻中度 `crop-and-resize` 的最优子空间保护。
4. **多通道统计保证不足**：v1 多通道合取规则依赖经验分位阈值，缺少任意通道相关性下有限样本分布无关的良性误指控率（$\text{Benign FFR} \le \alpha$）数学定理，也不支持视频/多图序贯审计。
5. **对称密钥第三方信任困境**：所有现有不可检测扩散水印均需私钥 $K$ 才能验证，第三方机构/法院/平台无法在不拿到密钥 $K$ 的前提下公开验证伪造结论。

---

## 2. 总体架构演进蓝图（`PilotBind v2` + `ZK-PilotBind`）

```mermaid
flowchart LR
    A["待生成提示词 y"] --> B["Pass 1 快速预览 (4-15步 Flow/DPM)"]
    B --> C["提取4路视觉描述子 (SSCD + DINOv3 + 8x8 Patch + Lab/Edge Phys)"]
    C --> D["Eigen-Waterfilling 正交基 U & 凸注水 gamma*(j)"]
    D --> E["精确 N(0,I) 高斯 CDMA 耦合 + 盲 GS++ 符号层"]
    E --> F["Pass 2 原生采样器 (零修改, TV=0 无感)"]
    F --> G["发布图 x_wm"]

    G --> H["公开验证前半段: FireFlow/DDIM 反演 + 公开特征提取"]
    H --> I["5G MIMO 去相关 + 2D TV-LASSO 稀疏恢复 (自动遮挡掩码 + 8x8 篡改热力图)"]
    I --> J["E-Value 多通道融合 + Conformal 4态保证 (Watermarked/Forged/Unverified/Unwatermarked)"]
    I --> K["可选扩展: ZK-PilotBind 线性内积零知识证明 (公开可验证)"]
```

---

## 3. Tier 1：立刻融入 `PilotBind v2` 的三大跨领域核心突破

### 突破 1：5G MIMO 多用户干扰消除（MMSE）+ 压缩感知 2D TV-LASSO 稀疏盲定位

- **灵感来源**：无线通信 5G Massive MIMO 联合去相关检测、压缩感知稀疏恢复（NeurIPS 2025）、`DINOv3` Gram Anchoring 局部稠密特征（Meta AI, `arXiv:2508.10104`）。
- **核心洞察**：
  - 在 `PilotBind` 中，验证端拥有查询图全部 $3 + M$ 路已知投影列向量构成的设计矩阵：
    $$H_{\text{query}} = \bigl[h_{\text{sscd}},\, h_{\text{dino}},\, h_{\text{phys}},\, h_{\text{cell},1},\, \dots,\, h_{\text{cell},M}\bigr] \in \mathbb{R}^{d \times (3 + M)}$$
    其中 $d = 16,384$，即使网格加密到 $8 \times 8$（$M = 64$），系统仍然**超定 244 倍**！
  - 对局部篡改（换脸、换物、MagicBrush 局部重绘），各格失配量 $\delta_m = 1 - \rho_m \in [0, 1]$ 具有天然的**空间稀疏性**与**2D 连通性**。
- **数学构造（零改动嵌入端与 $\mathcal{N}(0, I_d)$ 定理！）**：
  1. **联合 MIMO 去相关**：在每个有效频带 $b$ 上，先扣除导频 $g^{(0)}_b$ 得残差 $\hat{r}_b$，再用已知矩阵 $H_{\text{query}}$ 对全局与局部通道执行联合加权最小二乘 / 干扰消除，**彻底消除通道间与格子间 CDMA 串扰**。
  2. **2D TV-LASSO 稀疏篡改恢复**：令 $\tilde{r}$ 为扣除全局通道后的加权残差，求解凸优化问题：
     $$\hat{\delta} = \arg\min_{\delta \in [0, 1]^M}\; \frac{1}{2}\left\|\tilde{r} - \sum_{m=1}^{M}(1 - \delta_m)\,\tilde{h}_{\text{cell},m}\right\|_2^2 + \lambda_1 \|\delta\|_1 + \lambda_{\text{TV}} \|\nabla_{\text{2D}}\,\delta\|_1$$
  3. **自动死黑块遮挡识别（顺手治好 `erasing25`）**：当查询图存在局部零方差死黑/纯色遮挡格（`erasing25`）时，验证端自动掩蔽这些退化格，全局聚合改用 **Trimmed / 掩蔽后通道得分**，而把 `phys_lf` 作为独立的 Lipschitz 防 PGD 门控（不拉低全局均分）。
  4. **特征升级（可选）**：将通道 2 从 DINOv2 替换为 **DINOv3**（Gram Anchoring 显著消除大分辨率下的局部 patch 噪声退化）。
- **预期增益**：
  - 盲篡改定位从 `4×4 (AUROC 0.793)` 跃升至 **`8×8` 超分辨热力图（预期 AUROC `0.92–0.96`）**；
  - `pilotbind_k4_full` 的 `erasing25` 从 `50%` 恢复至 **`80%–85%+`**，Dist-9 池化同步站上 **`85%+`**。
- **验证成本**：极低（验证端 ~60 行 NumPy/SciPy 代码，可直接复跑已有 SD 2.1 图像，10 分钟内出结果）。

---

### 突破 2：双目标正交特征子空间 + 香农凸注水（Eigen-Waterfilling）与 Rectified Flow 极速反演

- **灵感来源**：
  - `EigenMark`（Dec 2026, `arXiv:2612.19030`）：用傅里叶协方差估计找出反演误差最小的正交稳定子空间 $U \in O(d)$，保持精确 $\mathcal{N}(0, I_d)$ 同时抗 `crop-and-resize`；
  - `FireFlow`（ICML 2025）& `RF-Inversion`（ICLR 2025）：针对 Rectified Flow / DiT（**FLUX.1 / SD 3.5**）的 8 步二阶高精度反演；
  - 信息论**香农凸注水（Waterfilling）**。
- **核心洞察**：
  - `EigenMark` 仅优化无内容绑定的普通 PRC 检测（完全不防 Imprint/Reprompt 伪造），只看了后向反演噪声这一个维度；
  - 内容绑定水印面临的是**双目标权衡**：同一潜空间方向 $u_j$ 既决定**前向 Pass-1→2 视觉漂移敏感度 $s_j$**，又决定**后向失真反演信噪比 $c_j$**。
- **数学构造（100% 保持精确 $\mathcal{N}(0, I_d)$ 多查询 IND\$-CPA！）**：
  1. 在目标模型（SD 2.1 / SDXL / FLUX）的 100 张无水印校准图上（完全免训练、模型级公开参数，与私钥 $K$ 独立），联合估计反演误差协方差 $\Sigma_{\text{inv}}$ 与前向敏感度谱，取正交基 $U \in O(d)$（由正交不变性，$z \sim \mathcal{N}(0, I_d) \iff U^\top z \sim \mathcal{N}(0, I_d)$）。
  2. 在正交基 $U$ 的各模态上，对前向漂移预算 $B$ 求解闭式凸注水优化，得到逐模态最优耦合强度 $\gamma_j^* \in [0, 1)$：
     $$\max_{\gamma_1, \dots, \gamma_d \in [0,1)}\; \sum_{j=1}^{d} \frac{c_j^2 \gamma_j^2}{1 - c_j^2 (1 - \gamma_j^2)} \qquad \text{s.t.}\quad \sum_{j=1}^{d} s_j \bigl(1 - \sqrt{1 - \gamma_j^2}\bigr) \le B$$
  3. 同步将 `PilotBind` 部署到 **FLUX.1 / SD 3.5**（配 8 步 `FireFlow` 反演 + 4–8 步直线流快预览）：利用直线 ODE 轨迹将反演信噪比推向 $c_{\text{inv}} \to 0.90+$、Pass-1 额外耗时降至 `< 20%`。
- **预期增益**：
  - 从“手工 4 段 DCT”升级为“**架构无关的最优信息论闭式解**”；
  - 覆盖 2026 顶会最看重的 **Rectified Flow (FLUX / SD3.5)**，同时自然获得 `EigenMark` 级别的轻中度裁剪缩放稳健性，且保持强内容防伪。

---

### 突破 3：E-Value 多通道无相关性假设融合 + Conformal 4 态有限样本保证

- **灵感来源**：
  - `E-Values Expand the Scope of Conformal Prediction`（Gauthier, Bach & Jordan, `arXiv:2503.13050`）；
  - `Towards Anytime-Valid Statistical Watermarking`（Huang, Xu, Ramchandran, Jiao & Jordan, `arXiv:2602.17608`）；
  - `Anytime-Valid Conformal Risk Control`（`arXiv:2602.04364`）。
- **核心洞察**：
  - 传统 $p$ 值合并 4 个未知相关性的视觉通道（SSCD / DINOv2 / Local / Phys-LF）时，Bonferroni 校正过于保守且在非高斯反演噪声下失效。
  - **E-Value 的核心超能力**：若 $E_1, \dots, E_K$ 在零假设下满足 $\mathbb{E}[E_k] \le 1$，则**无论各通道之间存在何种未知非线性相关性**，其任意加权平均 $\bar{E} = \sum_k w_k E_k$ 仍是严格有效的 E-Value；跨独立图像/视频帧连乘 $\prod_{t=1}^T \bar{E}_t$ 构成非负超鞅，支持**任意停机规则下的随时有效（Anytime-Valid）序贯审计**！
- **数学构造**：
  1. **单图多通道 E-Value 融合**：由导频解析标准误 $\hat{\sigma}_k$ 构造单通道似然比 E-Value $E_k = \exp(\lambda_k Z_k - \frac{1}{2}\lambda_k^2)$，按加权平均聚合，无需独立性假设即可给出严格伪造证据强度。
  2. **Conformal 4 态选择性保证（Finite-Sample Distribution-Free FFR Control）**：在独立校准集上对非一致性分数 $s(x)$ 做 Split-Conformal 校准，使 4 态输出自动满足：
     $$\Pr\!\bigl(\text{Verdict}(x) = \text{Forged} \;\big|\; x \text{ 为良性图像}\bigr) \;\le\; \alpha_{\text{FFR}}$$
     无需假设扩散反演噪声服从精确高斯分布，将所有不确定边界样本严格路由至 `Unverified`。
  3. **多帧 AI 视频 / 画廊序贯防伪**：对一段 AI 视频逐帧反演并连乘 E-Value，一旦累积证据越过 $1/\alpha$ 立即停机报 `Forged`，大幅节省高分辨率视频审计算力。
- **预期增益**：把工程阈值组合升级为 **NeurIPS / ICML 级有限样本统计定理**，且实现极轻（~50 行代码）。

---

## 4. Tier 2：安全顶会王炸或第二篇独立论文延伸

### 延伸 4：`ZK-PilotBind` — 全球首个可公开验证的不可检测防伪扩散水印

- **灵感来源**：`PVMark`（`arXiv:2510.26274`）、后量子格基零知识证明 `LaBRADOR`（CCS 2026）、非对称密码水印。
- **为什么别人做不了、只有 `PilotBind` 天然适配 ZKP？**
  - Tripwire-WM 与 `DCT-128` 必须在涉密端执行递归 **List-8 Fast-SCL Polar 树解码（`N=16,384`）**，包含海量非线性比较、排序、`logaddexp` 与 CRC，无法放入实用 ZK 电路。
  - `PilotBind` 废除了 Polar 解码，天然把验证拆成两段：
    1. **公开段（零私钥，任何人可执行）**：对查询图跑公开 DDIM / FireFlow 反演得 $\hat{w}$，跑公开 SSCD / DINOv3 / Phys-LF 提取 $v_{\text{query}}$；
    2. **涉密段（唯一进 ZK 电路的运算）**：仅需针对公开承诺 $\operatorname{Commit}(K)$ 证明 **线性符号匹配计数 + $O(d)$ 纯线性内积** $\langle \hat{r}, G_i^{(k)} v_{\text{query}}^{(k)} \rangle$！
- **落地价值**：彻底解决对称密钥水印的“第三方信任与验证接口泄露”悖论——无需把 SD/FLUX 或 DINOv2 塞进 ZK 电路，即可由模型方在毫秒–秒级向法院、媒体、平台出具**不泄露私钥 $K$ 的公开可验证伪造证明**。非常适合作为 **IEEE S&P / CCS / USENIX Security** 的独立杀手锏。

### 延伸 5：对抗潜空间联合优化攻击的“物理多维 Lipschitz 护城河”

- **动机**：v1 的通道 3（`16×16` 灰度亮度）已用闭式定理把像素 $\ell_\infty$ 40 步联合白盒 PGD 压至 `0/30`。面对更强的**潜空间联合优化攻击**（攻击者直接在 $z_0$ 空间用 LPIPS 预算同时优化 Imprint + SSCD + DINOv2 + 亮度），应将通道 3 扩展为 **`16×16` 零均值 Lab 三通道 + 多尺度 Sobel 边缘幅值**（仍保持严格 $\mathcal{O}(1)$ Lipschitz 闭式界），迫使任何潜空间伪造者陷入不可逾越的 **Cover-LPIPS vs Bypass Pareto 墙**（想过检测只能把封面图彻底涂毁成原图）。

---

## 5. 调研排雷：明确否决的 3 个热门方向（避免踩坑）

| 热门技术 | 为何调研后明确否决 | 省下的坑 |
| :--- | :--- | :--- |
| **Feynman-Kac / SMC 粒子引导**（ICML 2025） | 重要性重采样会以 $\exp(\lambda r(x))$ 倾斜生成分布，**直接摧毁 `PilotBind` 最核心的精确 $\mathcal{N}(0, I_d)$（$\text{TV}=0$）无感定理**。我们在无引导下已拿到 Clean `100%` 与 `AUROC 1.000`，绝不能舍本逐末。 | 避免为了微弱对齐增益丢掉密码学级无感证明 |
| **跨图固定几何同步锚**（类 `AnchorMark` 共享模板） | 多张图共享同一潜空间模板会**破坏多查询 IND\$-CPA 无感性**（攻击者平均 50 张图的反演噪声即可提取模板并针对性擦除）。抗几何必须走 `EigenMark` 式的正交稳定子空间。 | 避免被安全审稿人一击击穿多查询可检测性 |
| **Test-Time Training (TTT) / LoRA / 训练专用哈希网** | 破坏我们碾压 SemBind 与 Tripwire-WM（154 万图训练）的最大实用护城河——**100% Training-Free、零样本跨骨干迁移**。 | 避免回到高训练成本与域外退化的老路 |

---

## 6. 优先级与最小闭环执行顺序

| 阶段 | 任务 | 改动量 / 算力 | 明确验收门槛（Pass / Kill Gate） |
| :---: | :--- | :---: | :--- |
| **P1（立即可做）** | **MIMO 去相关 + 2D TV-LASSO 稀疏恢复 + 自动死黑块掩码 + 导频门限调紧**（`Z_abs_all < 8.0, Z_abs_shell < 7.0`） | ~80 行纯验证端代码，196 单卡 ~30 分钟 | `erasing25` `50% → ≥80%`；`ScrubShell/Reflect05` `15% → 0%`；`8×8` 盲局部定位 AUROC `≥ 0.90` |
| **P2（1–2 天）** | **E-Value 融合 + Conformal 4 态 FFR 定理** + `tripwire_appD` 对齐裁剪 PGD 复验 + **4 卡并行 `N=128` 预注册确认 & COCO-1K FID** | 196 四卡并行 ~3–4 小时 | `N=128` 下 Clean / Dist-9 / 兄弟图 Imprint / 良性 FFR 四项全部显著压制 `Tripwire AppD` 与 `DCT-128` |
| **P3（3–5 天）** | **Eigen-Waterfilling 正交基 + FLUX.1 (`FireFlow` 8 步) / SDXL 跨架构验证** | 196 四卡 ~半天 | 证明跨 SD 2.1 / SDXL / FLUX 即插即用，并在轻中度 `crop-resize` 上显著高于手工 DCT 基 |
| **P4（冲安全顶会加分项）** | **`ZK-PilotBind` 原型电路基准**（用 `Halo2`/`Noir`/`LaBRADOR` 测出线性内积证明耗时与证明大小，对比 Polar 不可行性） | CPU 基准 1–2 天 | 给出真实可复现的公开可验证证明时间（秒级）与证明体积，完成安全顶会闭环 |
