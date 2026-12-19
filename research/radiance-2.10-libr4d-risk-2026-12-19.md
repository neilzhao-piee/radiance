# Radiance 2.9.0 → 2.10.1：libr4d / qwen35_fp8 逐文件升级风险评估

日期：2026-12-19（AWST）。仓库：`/root/radiance-work`（fork `neilzhao-piee/radiance`，上游 remote `codeberg`）。
范围：**仅 libr4d（gfx1201/RDNA4 芯片库）与 arch/qwen35_fp8（现网模型 arch）**；core/、其他 arch、图像/视频/ASR 新 arch 不在本评估内。
上游把 release 压成单提交：`v2.9.0 → 666dc202 (2.10.0) → fb0b4a3c (2.10.1)`；两段都按 tag 对比：`v2.9.0..v2.10.0`、`v2.10.0..v2.10.1`。

## 0. 结论（TL;DR）

- **要升就钉 2.10.1，绝不钉 2.10.0**：2.10.1 六天内对 2.10.0 的自有新文件二次动刀（`moe.hip` 再 +1101、`hc_bf16.hip` 再 +618/−87、GDN 体内 20 行单行改、AR 2rank 修补），2.10.0 是半成品。
- **本机真正的回归面只有 4 个文件**：`moe_iqr`+`iqr_dec`（专家 trellis GEMM，上游注释点名 "Qwen3.8-Flash-Next's gate_up"）、`gdn_recurrent_update`（delta net 解码行）、`gemm_i8a8`（IQR trunk GEMM）、`ar_oneshot_2rank_exact`/rows 里的 AR 注册（TP2）。其余大改动（QSA pair、hc、h128 drafter 变体、vsa、ds41_ggml、twoshot_4/6rank）**现网模型不会发射这些行**，属零暴露。
- **数值口径**：上游对新的融合行（`gemm_i8a8_gated`、`moe_gemm_i8a8_gated`、sdot4 MoE decode）明确写 "byte-identical / 100% bit-identical"；但 **moe_iqr 的 trellis 泛化改写和 GDN 工作组重构没有这类声明**，是仅有的两处可能改变输出字节的改动 → 升级验收要用 greedy 温度 0 的固定提示对照。
- 净判断：**值得升**。改动方向（FFN 门控融合省一趟 bf16 平面、trellis 行消 VGPR 溢出、GDN 值头切分）正对 .141 的 decode 瓶颈；回归面集中、可用启动日志行名 + deepbench + greedy 对照全部兜住。

## 1. 现网映射（证据链）

现网 = `qwen3.8-next-flash-uncensored-iqr-v4.rad`，2×R9700 (gfx1201)，`tp:2`，`kv-cache-dtype: i8`，IQR-V4 专家，YaRN 393216。

| 现网热路径 | 对应 libr4d 行/文件 | 证据 |
|---|---|---|
| 路由专家 GEMM（4-bit 计算 trellis） | `r4d_moe_iqr.hip` + `r4d_iqr_dec.h` | `r4d_moe_iqr.hip` 注释：packed map forms "**Qwen3.8-Flash-Next** 4-bit, 2^16-state"；`arch/qwen4exp_fp8` 才用 IQ5R/IQ6R |
| trunk 线性（FWHT-128 旋转 int8，i8a8h） | `r4d_gemm_i8a8.hip`（`gemm_nt_q*`） | qwen35_fp8 2.10.1 declare 注释："trunk_i8 … read by gemm_nt_q against rotated int8 activations (i8a8h / w*a8i8h)" |
| GDN delta net 解码（conv+recurrent+had 融合） | `r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip` | `arch/qwen35_fp8/qwen35_fp8.cpp` 发射 `gdn_conv_recurrent_update_had`、`gdn_*` 行 |
| 全注意力（head_dim 128，gqa 8，i8 页缓存） | `r4d_attn_paged_gqa8.hip`（`attn_decode/prefill_h128_gqa8_i8`） | 文件即 h128/gqa8 实例化；11-26 调研候选 5d4431b8 即 gfx1201 head_dim128 行 |
| TP2 融合 all-reduce（+rmsnorm+FWHT+i8 量化） | `r4d_ar_oneshot_2rank_exact.hip`、`r4d_fused_quant.hip`、rows 注册 | qwen35_fp8 发射 `ar_rmsnorm_had_quant_i8g`；该行在 rows.cpp `kChained` 常开链名单里 |
| MoE 路由/散射/收集 | `r4d_moe.hip`（router/scatter/gather 部分）、`r4d_moe_gather.h`、`r4d_moe_sort.h` | decode 每步都走 |

**不发射**（零暴露，只增镜像体积）：`r4d_attn_qsa_pair_i8/bf16`（Qwen4exp QSA 配对注意力）、`r4d_qsa_score_h16_bf16`、`r4d_hc_bf16`（Qwen4-Exp/Hy4 超连接）、`r4d_attn_paged_h128_gqa4w/9w/6`（DFlash2 drafter、Laguna/Nanbeige）、`r4d_attn_embed_h64`（DS41/Nemotron 视觉塔）、`r4d_ar_ihc_junction`、`r4d_ar_twoshot_4rank_coded_u4`、`r4d_ar_entry`、`r4d_ds41_ggml`、`r4d_vsa`（Kandinsky）、`r4d_nemotron_bf16`。

## 2. 逐文件明细

### 2.1 与现网直接相关（回归面）

| 文件 | 2.10.0 | 2.10.1 | 改了什么 | 数值声明 | 风险 |
|---|---|---|---|---|---|
| `r4d_moe_iqr.hip` | +216/−77 | — | trellis 位宽 3..6 bit 泛化；token 索引压进单 VGPR/块腾出 16 VGPR（3..6-bit NT=8/12 spill-free）；mode 位重排（`yfast`、`allow_dot`、`skip_mod6+1`） | 无 | **高**（现网专家 GEMM 的算术/排布都动过） |
| `r4d_iqr_dec.h` | +60/−16 | — | trellis 解码原语：新 `pack4`、`load_dw`/`own_scale`/`fold_scale` 改签名与装载路径 | 无 | **高**（同上，配套） |
| `r4d_gdn_recurrent_update_…hip` | +269/−130 | +20/−20（体内） | 工作组重构：值头按 VS 切片多工作组共读一个 key head；kVsFused 时 anc stamping 推迟到最后到达的工作组 | 无（旧注释的 bit-identical 折量化声明保留） | **高**（decode 每步每层；2.10.1 又改了 20 行=2.10.0 版有毛病） |
| `r4d_gemm_i8a8.hip` | — | +255/−4 | 全部在 2.10.1：新 `gemm_i8_kpar_multi`（多切片一趟）、新**融合行 `gemm_i8a8_gated`**（gate_up GEMM+SiLU+FWHT-128+i8 量化一趟，省掉 [M,2·ff] bf16 平面和 `gated_had_quant_i8g` 发射；M≤64） | "byte-identical to K-parallel gemm_i8a8 + gated_had_quant_i8g" | **中低**（新行 NOTUNE + 字节一致声明；但它是 `R4D_PRIO_ONLY` 直接顶替旧两趟） |
| `r4d_attn_paged_gqa8.hip` | +2 | +8 | 只给 h256、block_size=4、gqa4/8 的实例加了 "qsa_pair" 新核重定向；**h128/gqa8/i8 实例本体未动** | — | **低** |
| `r4d_ar_oneshot_2rank_exact.hip` | +54/−25 | +29/−7 | `r4d_ar_ipc_alloc` 调整；`gather_hc_write` 多处改；2.10.1 新增 `r4d_ar_gather_inv_kernel` | 无 | **中**（TP2 管道；2.10.0→2.10.1 在此又动=2.10.0 曾坏） |
| `r4d_rows.cpp`（AR 注册） | +378/−39 | +27/−2 | `cArGather2/4` dtype 扩 `i8 u8 fp8_e4m3`（只扩不缩）；2rank gather 与 wht6 行的 init 由 `r4d_rad_ar_init` 改 `r4d_rad_ar_win_init`；DS41 链名单拆成 常开/`RADIANCE_DS41_CHAIN` 两档（现网行 `ar_rmsnorm_had_quant_i8g` 仍在常开 kChained） | — | **中**（win_init 是行为变化，但只换握手窗口） |
| `r4d_moe_gather.h` | +119/−21 | — | 新 self-token 快路径（`kGatherSelfT=512`）、`gather_weight` 支持非 f32 权重表、gather_body 重排、`r4dchain_moe_gather` 链接形式扩展 | 无 | **中**（decode 每步收集） |
| `r4d_moe_sort.h` | +15/−3 | — | `sort_place` 保护逻辑扩展 | 无 | 低中 |
| `r4d_fused_quant.hip` | +277/−40 | — | 主体是四卡融合 AR 行（无关）；`r4dchain_rmsnorm_quant` launch_bounds 微调；fp8 gated quant 在 nkb==1 时 8 行并一工作组（"Numerics are wave-local"） | 半 | **低中**（fp8 路径与本机 i8g 行不同源） |
| `r4d_moe.hip` | +141/−68 | +1101/−0 | 2.10.0：scatter/gather/router 小改；2.10.1：**新** `moe_down_dec_kernel`（W4/I8 下投影解码融合）与 "moe_gemm_i8 sdot4 decode v2"（`__builtin_amdgcn_sudot4` RDNA4 指令，零 LDS 零 barrier，声称 100% bit-identical to `moe_gemm_q_kernel`）+ 新行 `moe_gemm_i8a8_gated` | 有（sdot4 行） | **低中**——这些行服务 i8 专家（DS41/Laguna），本机 4-bit trellis 走 `moe_iqr`，不会被选中；只有 launcher 分支变多的间接风险 |

### 2.2 零暴露（其他模型专用）

`r4d_hc_bf16.hip`（2.10.0 +404/−205、2.10.1 +618/−87——**改动量最大，但服务 Qwen4-Exp/Hy4-flash/Laguna 的超连接行，qwen35_fp8 不发射**）、`r4d_attn_qsa_pair_i8/bf16`、`r4d_qsa_score_h16_bf16`、`r4d_qsa_score_bf16`（4+4 行，qwen4exp 才用）、`r4d_attn_paged_h128_gqa4w/9w/6`、`r4d_attn_decode/prefill_h256_gqa6`（Qwen3.5-27B/Qwen4 head_dim 256 行）、`r4d_attn_embed_h64`、`r4d_vsa`、`r4d_ds41_ggml`、`r4d_ggml_wmma`（IQ2_XXS/Q8_0 decode，非本机）、`r4d_ar_*`（4/6rank、ihc、entry）、`r4d_attn_paged_gqa4w…`、`r4d_model_bf16`、`r4d_nemotron`、`r4d_qk_norm_rope_gate`（16/15 小改，低）。

### 2.3 qwen35_fp8 arch 插件（全部改动，共 2 hunk）

1. `declare_trunk`：i4r/i6r 旋转 KV 缓存的几何白名单从 gqa∈{6,12} 扩到 {4,6,8,12}——**纯放宽，本机用 i8 不走这条路**。
2. 元数据注释按 `m.trunk_i8`（IQR 容器）/fp8/`QWEN35_BF16` 三种 trunk 分别措辞——**纯 rad_note 文案**，无行为。
   → arch 侧风险≈0；行为变化全在 libr4d。

### 2.4 其它

- `r4d_selftest.cpp`：两版合计 +655/−40，给新核与 trellis 行加了成套自检（质量信号正向）。
- `r4d_plugin.h` +37、`r4d.h` +57：新增行声明与 TU 名单（CMakeLists +1）；arch 插件 ABI 47→51（本机不装插件，无影响）。
- KV/prefix-cache-save 格式：在 libr4d/qwen35 两路 diff 里未发现 save 版本/layout 常量变化；不能排除 core 侧变化 → 按"升级后首会话冷一次、save 自动再生"（2.9.0 先例）对待即可，引擎自校验 model/build/KV layout。

## 3. 对 .141 的预期收益（为什么值得升）

1. **decode FFN**：`gemm_i8a8_gated` 把 gate_up+SiLU+FWHT+量化合成一趟（M≤64 覆盖解码+投机块），省一个 [M,2·ff] bf16 平面和一次发射——IQR trunk 直接受益，且字节一致。
2. **专家 GEMM**：4-bit trellis 行消 VGPR 溢出（16 个）——本机 decode 曾是 VGPR/占用率敏感点（历史 A/B 反复调过 MoE 行）。
3. **GDN**：值头切分提高 delta net 解码并行度；2.10.1 已二次修正。
4. 附带：`skip_mod6`/`a_group 128|256` 等约束扩展，后续调优旋钮变多。

## 4. 升级验收清单（对应上面的风险面）

1. 只 pin **2.10.1** digest（Docker Hub `stilldeadcode/radiance:2.10.1`，manifest 前缀 `50b818f1`；按惯例现场取全 digest）。
2. 容器内 `radiance --check` 过后 force-recreate（55–70 s 就绪；预期首会话冷、prefix save 自动再生）。
3. **行名对照**：boot 日志 grep 现网行（`attn_decode_h128_gqa8`、moe trellis 行、`gemm_i8a8_gated`/`moe_gemm_*`、`ar_rmsnorm_had_quant_i8g`），确认没有行退到 libgeneric/回退路径（回退=芯片库缺行的信号）。
4. **greedy 对照**：温度 0、固定 3 条提示（含 1 条深上下文），对比 2.9.0 的输出前 ~200 token；moe_iqr/GDN 无字节一致声明，**输出漂移不是 blocker，但要看质量**（沿用 2.6.0 冒烟：chat/tools/视觉半红半蓝）。
5. **deepbench A/B**：cold prefill 4k/16k/131k + decode p50，对 2.9.0 基线；另看真实流量 24 h 的 decode p50/p90 与 host-copy 警告数。
6. 回滚锚不动：2.9.0（`cd312e7a…` .env pin）、2.6.0、2.4.1 都在机上，改 .env 一次 recreate。

## 5. 关键指针

- 上游：codeberg `StillDeadcode/radiance`，`v2.9.0..v2.10.0`=666dc202、`v2.10.0..v2.10.1`=fb0b4a3c（均 squash 单提交，无正文；本评估全部从 diff 逆推）。
- 现网映射证据：`libr4d/r4d_moe_iqr.hip`（trellis forms 注释）、`arch/qwen35_fp8/qwen35_fp8.cpp`（`gdn_*`/`ar_rmsnorm_had_quant_i8g`/trunk_i8 注释）、`libr4d/r4d_rows.cpp`（kChained、cGemmNtQGatedIqr/I8、cMoeGemmI8Gated）、`libr4d/r4d_attn_paged_gqa8.hip`（h128 gqa8 i8 实例）。
- 历史基线与流程先例：`facts/machines/t5820-dualr9700.md`（2.9.0/2.6.0 升级窗实测数、digest 钉法、envpatch.py、watchdog 停复）；本报告结论待升级后回写该文件。

## 6. 实测结果（2026-12-19 19:04–19:30 AWST 升级窗，实际执行）

**结论：2.10.1 与 2.10.0 均不可用，已回滚 2.9.0。等 2.10.2+。**

### 2.10.1（50b818f14d8e…）——**启动崩溃**
- `--check` 通过（exit 0），但 `up -d --force-recreate` 后**崩溃循环**：
  `44 device band(s) resolved to no kernel — moe_gemm_q_gated … does not read '…ffn_gate_up_exps.0.weight' encoded trellis:codes=u4…`
- 根因（上游 bug，12-16 后 main 无修复）：2.10.1 在 `arch/common/rad_block_moe_q.h:1993-2000` 对**所有**满足几何的单队列 i8a8h MoE 声明 fused `moe_gemm_q_gated`——但 trellis(u4) 编码的 cohort 的 `edtype_of()` 也返回字符串 `"i8a8h"`（i8 与 trellis 靠 layout hook 区分，不在 dtype 名里），而 libr4d 新行只认 i8 权重。任何 IQR-trellis 专家模型（含本机）必崩。**无配置开关可绕**。
- 代价：restart-loop ~6 分钟（19:0x–19:1x）期间 .141 不可用；回滚 2.9.0 用 50 s。

### 2.10.0（b2faff5c2483…）——能跑，但**中深度 decode 回退**
| deepbench 点（3 次跑） | 2.9.0 pre | 2.10.0 post | Δ |
|---|---|---|---|
| cold prefill 16k / 131k | 5798 / 5336 | 5887 / 5485 | **+1.5% / +2.8%** |
| decode 4k / 16k / 131k | 240.2 / 228.5 / 206.9 | 241.5 / 234.5 / 207.9 | ≈持平（+0.5~2.6%） |
| **decode ~41k 档**（现网 p50≈47.7k！） | **181.4（acc 67%）** | **162–163（acc 56%）×3 复跑** | **−10%，可复现非噪声** |
| warm pass2 65k | 115.9 | 150.5 | +30%（口径怪，参考） |

- 49k 点是 draft acc 塌（67→56%，draft 提案反增 129→144）——core/sched 的 `mtp_couple_plan` 2.10.0 改动嫌疑最大；无 env 开关可关。
- 质量（greedy temp0 四探针）：collatz/zh 逐字一致、pattern_6k 前 400 token 一致、explain_metals 措辞微漂（均正确）——可接受。
- 视觉冒烟：与 2.9.0 **逐项一致**。
- 净判断：prefill 的 +2% 抵不过现网中位深度 decode −10%，**否决**。

### 遗留与后续（2026-12-19 晚更新）
- 两镜像（2.10.0/2.10.1）已 pull 到 .141 本地，下次试验不用重拉。
- **复查上游**：①trellis-gated 崩溃**已有 issue** #1343（评论里连机型/镜像 digest 都和我们一样）+ #1382/#1389，作者 12-18 注记**已修随下个 release**（merge via #1338）；main 未推新提交、无 2.10.2 镜像 → 不重复投①，只在 #1343 补确认评论（草稿 `.30:/root/radiance-upgrade-2101/issue-B-comment-on-1343.md`）。②（~41k 档 draft-acc 回退）查重无重复 → 新 issue 草稿 `.30:/root/radiance-upgrade-2101/issue-A-mtp-acceptance-regression.md`（内嵌复现脚本，含 `--draft-min-accept/--draft-max-lanes` 适用性一问）。
- - GitHub 公开留档：回归=#1（https://github.com/neilzhao-piee/radiance/issues/1）、已知问题=#2（https://github.com/neilzhao-piee/radiance/issues/2，注明上游已修待 release）。
- **12-19 晚续3**：已投上游 Codeberg——新 issue [#1469](https://codeberg.org/StillDeadcode/radiance/issues/1469)（41k 回退）、#1343 确认评论（含 --check 查不出 band-resolve 的提示）。GitHub #1 已回填链接。
等 2.10.2+；重验顺序：--check → **compose run 前台真启动**（--check 查不出 band-resolve 崩溃）→ recreate → 行名 grep → greedy → deepbench（**41k 档必测**）。
