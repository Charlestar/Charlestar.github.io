---
layout: post
title: "量化模型怎样验收：从参考数值到真实内核与服务质量"
subtitle: "用严格的 CPU 检查工具串起量化合同、有效 token 计数、内核对齐和服务证据"
date: 2026-11-28
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 120
technology_year: 2026
mathjax: true
tags: [模型量化, LLM推理, 工程实践]
---

把模型文件压到原来的四分之一，随手问几道题也能正常作答，这样就能放心上线了吗？远不够。它可能把 zero point 配错了一位，可能把高低半字节（nibble）读反了，也可能量化本身没错，但运行时根本没走低精度核函数而是悄悄回退到了浮点路径。哪怕这些底层环节全对，长上下文精度退化、首 token 延迟（TTFT）和高并发下的尾延迟依然是另一套账。

前面几篇分别拆解了量化格式、校准算法与旋转优化，作为系列的收官篇，本文把这些环节重新接成一条可落地的**量化验收工程链**：面对一份确定的量化产物，按层次依次回答四个核心问题——**数值是否自洽、内核是否算对且真跑了、下游任务退化是否在容忍线内、线上服务收益是否真实存在。** 每一关都有自己独立的对照基线，绝不能拿前一关的绿灯替后一关背书。

为避免纸上谈兵，本文配套提供一个零第三方依赖的 Python 标准库 CPU 检查工具 [quantization-acceptance.py](https://github.com/Charlestar/Charlestar.github.io/blob/master/scripts/quantization-acceptance.py)。它读入一份严格约束的 JSON 证据文件，精确核算张量误差、已对齐 logits 的分布指标（KL 散度、困惑度等）以及一种明确的 UINT4 打包合同。需要明确它的定位：它是验收链前端的**数值与打包审计器**，不下载模型、不驱动 GPU，也绝不会替整个上线流程签发“已全部验收”的总证书。

## 1. 把一次验收拆成六种证据

把一个 BF16 基线模型做成量化模型并推上线，最忌讳等到最终问答效果崩了才回头盲猜原因。最稳妥的排障法是**每次只引入一类变化**，把整个流程拆成六道关卡，逐关隔离变量：

| 关卡 | 对照双方 | 本关能证明什么 | 不能跨关推断什么 |
| --- | --- | --- | --- |
| 1. 浮点图改写 | 原浮点模型 vs 融合/缩放/旋转后的浮点模型 | 图改写在测试输入上数值等价（误差在容差内） | 量化精度和低精度执行无误 |
| 2. 量化数值参考 | 原始浮点张量 vs 声明规则的伪量化（Q/DQ）重构 | 量化公式、舍入与误差分布可复现 | 压缩打包字节或 GPU 核函数正确 |
| 3. 打包布局 | 已知整数 codes、固定字节向量 vs 独立解包结果 | 该物理布局下元素、填充与元数据映射一致 | 推理后端实际按此布局读取并执行 |
| 4. 真实内核 | 目标低精度核函数 vs 同一量化数据的高精度参考 | 指定形状、dtype 和硬件下的算子实现对齐 | 整座模型的端到端任务质量不退化 |
| 5. 模型质量 | 同一评测协议下的基线模型 vs 量化模型 | 指定任务集、样本和上下文内的回归幅度 | 未覆盖领域或更长上下文同样安全 |
| 6. 在线服务 | 相同流量与硬件资源下的基线服务 vs 量化服务 | 延迟、并发容量、SLO 达标率与成本实测差异 | 换硬件或换业务负载后收益不变 |

这种分层隔离在排错时立竿见影。例如 [SmoothQuant]({% post_url 2026-04-26-smoothquant-w8a8-activation-outliers %}) 的通道缩放或 [QuaRot/SpinQuant]({% post_url 2026-08-10-quarot-spinquant-rotation %}) 的正交旋转，必须先关闭量化开关核对第 1 关：否则融合写错与正常的低比特舍入误差混在一起，根本无从下手。

同理，第 4 关的真实 GPU 核函数也应先对齐“**同一份量化数据的高精度参考计算**”，再去和原始 BF16 基线做总回归。直接看与原始 BF16 的总差值，会把“算法本身的量化损失”和“核函数写反高低位或 scale 索引错位”彻底搅成一团。

## 2. 先确定这份产物和这次评测是什么

数值比对要求固定输入，工程验收还必须固定**产物身份**与**评测协议**，否则不同人、不同时间跑出的数字根本无法对齐。一份完整的验收记录至少要锁定两条清单：
- **产物侧**：基座模型与 LoRA adapter 的不可变版本哈希（revision）、导出量化文件的 SHA-256、完整量化配方（recipe）与分组轴、校准集样本及其顺序、导出器与推理后端版本号；
- **评测侧**：tokenizer 版本、对话模板（chat template）、截断与位置编码规则、上下文长度、数据集 revision 及逐样本唯一标识。

这些元信息绝非形式主义。例如两个 tokenizer 哪怕词表大小完全相同，同一个 token ID 映射的文本也可能不同；两批 logits 哪怕矩阵形状都是 $$N\times V$$，也可能算自不同的对话前缀。只看张量 shape 一致，无法保证语义对齐。

此外，**校准集必须与独立评估集严格隔离**：拿同一批文本既用来搜索最优 scale、挑选最佳量化配方，又用来汇报最终精度，相当于把选参过拟合泄漏进了验收分数。基线与量化模型必须在同一套协议下评测，并留存逐样本日志以便回溯异常。

关于复现性，固定随机数种子（seed）只能约束部分采样随机性，并不能承诺跨 PyTorch 版本、跨驱动或跨 GPU 架构逐 bit 复现。[PyTorch 2.8 可复现性文档](https://github.com/pytorch/pytorch/blob/v2.8.0/docs/source/notes/randomness.rst) 明确区分了随机种子、确定性算法开关与软硬件环境边界，因此必须连同版本、设备与执行配置一并归档。

配套工具报告中的 `input_sha256` 同样有清晰的边界：它对**本次实际读入的原始文件字节**做哈希（哪怕只改动空格、换行符或 JSON 字段顺序，哈希都会改变）。它能确凿回答“这份验收报告对应磁盘上哪份输入文件”，却无法鉴别这份文件是不是诚实地由某个模型导出——即使有人在 JSON 的 `external_evidence` 里手动写上 `kernel_pass: true`，工具也只把它当未经核实的外部声明，绝不升级为本地已验证证据。

## 3. 运行一份严格但有意收窄的 CPU 检查

在仓库根目录，使用 Python 3.10 及以上版本即可运行内置自测：

```sh
python -B scripts/quantization-acceptance.py --self-test
```

自测覆盖 60 项检查，包括最近偶数舍入（RNE）、整数 zero point 加法顺序、已知 nibble 打包向量、奇数尾部填充、张量误差、mask 与困惑度（PPL）口径，以及故意注入的 schema、打包和数值越界故障。自测通过时，JSON 中的 `self_test.status` 为 `passed`，但顶层 `status` 依然明确标记为 `incomplete`——借此提醒使用者，真实模型、GPU 内核与服务关卡尚未执行。

命令行接口有意保持严格且无歧义，仅提供两个互斥模式：`--self-test` 与 `--input PATH`。缺参数、拼错选项、使用缩写或同时传入两个模式都会直接以非零退出码报错，绝不静默回退到示例数据。运行成功时 `stdout` 仅输出合法 JSON，所有错误诊断均写入 `stderr`。

### 输入的三组数据互不自动关联

v1 格式要求顶层提供整数 `schema_version: 1`，并至少包含 `tensor`、`logits`、`uint4` 三组可计算数据中的一组；未提供的组在报告里标记为 `skipped`：

| 数据组 | 输入合同 | 工具实际核算内容 |
| --- | --- | --- |
| `tensor` | 非空、等长的一维有限 `reference`/`candidate` 数组 | 这批展平数值的误差指标（不推断层或 head 形状） |
| `logits` | 同形状非空 $$N\times V$$ 数组（$$V\ge2$$），配 $$N$$ 个整数 `targets` 与 $$N$$ 个布尔 `mask` | 同一批 `mask=true` 行上的 KL 散度、top1 一致率、NLL 与 PPL |
| `uint4` | `codes`、`packed_bytes`、`logical_length`、正 `scale`、整数 `zero_point` 及固定 `rounding`/`layout` | `low_first` 打包一致性校验、按该合同反量化结果及端点占比 |
| `external_evidence` | 可选 JSON 对象 | 原样归入 `reported_unverified`，绝不升级本地验证作用域 |

下面是一份可直接存为 UTF-8 `evidence.json` 的合成样例：其中第 2 行 logits 被 `mask` 排除，外部声明的 `kernel_pass: true` 则用来演示工具不会采信未经核实的外部字段。

<!-- fixture: quantization-acceptance-v1-evidence -->
```json
{
  "schema_version": 1,
  "tensor": {
    "reference": [1, 2],
    "candidate": [2, 4]
  },
  "logits": {
    "reference": [[0, 0], [0, 0]],
    "candidate": [[0, 0], [0, 2]],
    "targets": [0, 0],
    "mask": [true, false]
  },
  "uint4": {
    "codes": [0, 1, 2],
    "packed_bytes": [16, 2],
    "logical_length": 3,
    "scale": 0.5,
    "zero_point": 1,
    "rounding": "ties_to_even",
    "layout": "low_first"
  },
  "external_evidence": {
    "kernel_pass": true,
    "model_revision": "not authenticated"
  }
}
```

保存后运行：

```sh
python -B scripts/quantization-acceptance.py --input evidence.json
```

这份样例应给出清晰可手算的结果：
- `tensor`：MSE 为 2.5，相对平方 L2 为 1，cosine 约为 1；
- `logits`：只评分 1 行，KL 为 0，top1 一致率为 1，两侧困惑度（PPL）均为 2（第 2 行虽发生了明显分布偏移，但因 `mask=false` 按统一口径不计入任何指标）；
- `uint4`：校验打包一致，反量化还原为 `[-0.5, 0, 0.5]`。

还需明确：同一份 JSON 里的三组数据在语义上是彼此独立的声明。工具不会因为它们写在同一个文件里，就私自把 `tensor.reference` 当作 `uint4` 的量化前原始浮点权重，也不会把这些 logits 与外部元数据里的 `model_revision` 自动绑定。

### 让输入错误与数值失败真正失败

审计工具最怕“静默容错”——把脏输入悄悄转成默认值，最终掩盖 bug。因此配套脚本从解析到计算都设置了严格防线：
- **严格类型与结构校验**：JSON 里的 `1.0`、`1`、`true` 绝不混用——版本号、`codes`、`targets`、`zero_point` 和长度必须是真正的 JSON 整数，`mask` 必须是真正的布尔值；空数组、行长不一的 ragged 矩阵、未知字段、重复 key、非法 code、非正 scale 和越界 target 一律拒绝。即便是被 `mask=false` 跳过的行，也必须先通过完整 schema 校验，防止用 mask 藏起非法 target 或 `NaN`。
- **IEEE 754 binary64 精度与解析边界**：用于数值计算的整数必须能无损转成 64 位双精度浮点（因为 binary64 只有 53 位有效尾数，$$2^{53}+1$$ 无法精确表示会被拒绝，而可精确表示的偶数 $$2^{53}+2$$ 合法，避免两个不同整数转成同一浮点数造成“假零误差”；普通小数字面量按 binary64 舍入，不参与计算的外部整数 metadata 则不做浮点限制）。针对 Python 默认 `json` 模块允许重复 key、`NaN`/`Infinity` 以及超大/超小字面量的问题，工具先严格按 UTF-8 解码，利用自定义解析钩子拒绝非标准常量、重复键、溢出为无穷的字面量（如 `1e400`）以及非零字面量直接下溢成零（如 `1e-400`），输出端也禁用非标准浮点常量。[Python JSON 文档](https://docs.python.org/3.13/library/json.html)
- **计算期上溢/下溢与未定义区分**：即便输入全有限，中间计算仍可能上溢成无穷（如 $$10^{308}-(-10^{308})$$ 或 $$\exp(1000)$$），或者非零误差的平方与比值在 binary64 下溢成零。遇到这些越界情形，工具会直接返回带阶段和字段定位的 `numeric_error`，绝不悄悄加个 epsilon 敷衍或把下溢冒充零误差。与此同时，若 `reference` 本身全零导致相对误差或 cosine 在数学上未定义，工具会明确返回 `null` 及原因，与计算失败清晰区分（仅在 log-softmax 中允许极小指数项下溢，因为后续不再对其直接取对数）。

退出码同样分层：`0` 仅表示当前 CPU 范围计算完成；CLI 或输入 schema 错误返回 `2`；数值越界、packing 校验不通过或自测失败返回 `1`。工具刻意不输出笼统的 `accepted: true`，也不替业务硬编码通过阈值。

## 4. cosine 很高与饱和率很低都可能误导

进入具体指标时，最容易踩的坑是**只看单一指标，或没写清指标定义**。

对参考向量 $$x$$ 和候选向量 $$y$$，本文采用均方误差与相对平方 L2 误差：

$$
\mathrm{MSE}
=\frac1n\sum_i(y_i-x_i)^2,
\qquad
\mathrm{relative\_squared\_l2}
=\frac{\sum_i(y_i-x_i)^2}{\sum_i x_i^2}.
$$

这里显式写为“相对平方 L2 误差”（而不是含糊地统称 NMSE，因为不同团队对分母是否去均值、是否开方定义不一），分母为零时未定义。

为什么不能只盯余弦相似度（cosine）？因为 cosine 只衡量向量方向，对整体幅值缩放完全盲视。拿前面样例中的 $$x=[1,2]$$、$$y=[2,4]$$ 一算便知：所有元素都被错误放大了一倍，MSE 高达 2.5、相对平方 L2 高达 1，但 cosine 依然是完美的 `1.0`！单靠 cosine 阈值，足以放过严重的 scale 翻倍 bug。

另一个常被说混的指标是“饱和率（saturation / clipping rate）”。对带整数 zero point 的仿射量化：

$$
u_i=\operatorname{RNE}(x_i/s)+z,
\qquad
q_i=\operatorname{clip}(u_i,q_{\min},q_{\max}),
$$

实际上存在三个完全不同的比例：
1. **code 截断比例（code clamp fraction）**：舍入后的整数 $$u_i$$ 真正越出 $$[q_{\min},q_{\max}]$$ 并被 `clip` 拉回的比例；
2. **端点占比（endpoint fraction）**：最终编码 $$q_i$$ 恰好落在 $$q_{\min}$$ 或 $$q_{\max}$$ 两个端点上的比例；
3. **量化前越界比例（pre-quant range exceed fraction）**：原始浮点值 $$x_i$$ 超出最大/最小重构区间 $$[s(q_{\min}-z),\,s(q_{\max}-z)]$$ 的比例。

拿 $$s=1,\ z=0$$、码域 $$[-7,7]$$、输入 $$[0,\ 7,\ 7.2,\ 100]$$ 一算，三者立刻分道扬镳：`7.2` 虽然超出了最大重构值 7，但最近偶数舍入后正好等于 7，并没有触发整数截断；而 `7` 本身完全在合法范围内，最终也落在端点上。于是三个比例依次是 **1/4、3/4、2/4**——不先写明口径，报告里的“饱和率”就无法跨实验比较。

<!-- example: quantization-acceptance-tensor-and-clamp -->
```python
import math

reference, candidate = [1.0, 2.0], [2.0, 4.0]
sse = sum((y - x)**2 for x, y in zip(reference, candidate))
ref_square = sum(x*x for x in reference)
cand_square = sum(y*y for y in candidate)
cosine = sum(x*y for x, y in zip(reference, candidate)) / math.sqrt(ref_square*cand_square)
assert sse / len(reference) == 2.5
assert sse / ref_square == 1.0
assert math.isclose(cosine, 1.0)

values, scale, zero, qmin, qmax = [0.0, 7.0, 7.2, 100.0], 1.0, 0, -7, 7
raw = [round(x / scale) + zero for x in values]
codes = [max(qmin, min(qmax, q)) for q in raw]
clamp_fraction = sum(not qmin <= q <= qmax for q in raw) / len(values)
endpoint_fraction = sum(q in (qmin, qmax) for q in codes) / len(values)
range_fraction = sum(not scale*(qmin-zero) <= x <= scale*(qmax-zero)
                     for x in values) / len(values)
assert raw == [0, 7, 7, 100]
assert codes == [0, 7, 7, 7]
assert (clamp_fraction, endpoint_fraction, range_fraction) == (0.25, 0.75, 0.5)
assert round(0.5) + 1 == 1 and round(0.5 + 1) == 2
print("MSE / relative squared L2 / cosine:", sse / 2, sse / ref_square, cosine)
print("code clamp / endpoint / original range:", clamp_fraction, endpoint_fraction, range_fraction)
```

代码末尾还验证了一个容易写反的顺序细节：在最近偶数舍入下，“先舍入再加整数 zero point”与“先加 zero point 再舍入”在中点处结果不同——`round(0.5) + 1 = 1`，而 `round(0.5 + 1) = 2`。例如 [ONNX QuantizeLinear opset 13](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html#quantizelinear-13) 对 INT8/UINT8 规定的是先对商做最近偶数舍入再加零点；本文 UINT4 合同沿用同类仿射顺序（opset 13 本身未定义 UINT4 算子）。

## 5. packing 检查必须有独立的已知答案

检验字节打包（packing）有一个经典反模式：只测自洽往返 `unpack(pack(codes)) == codes`。如果打包和解包不小心同时把高低半字节写反了，往返测试照样绿灯，可交到外部推理核函数手里立刻全盘错位。

可靠的做法是**对照一份手算确定的黄金字节向量（golden vector）**。以本文 v1 的 `low_first` UINT4 约定为例，每字节低 4 位存偶数元素、高 4 位存奇数元素：

$$
b_i=q_{2i}+16q_{2i+1}.
$$

当输入 `codes` 为 `0..15` 时，独立手算出的十六进制字节序列必定精确等于 `10 32 54 76 98 ba dc fe`。奇数尾部也必须有明确合同：例如 `[0, 1, 2]` 打包成 `[0x10, 0x02]`，最后字节未使用的 high nibble 必须补零，`logical_length` 为 3，解码时多出的填充位不计入样本数。

校验 `uint4` 组时，工具依次核对字节长度与尾部填充、比对解包出的 codes 与输入 codes，最后按仿射公式还原浮点值：

$$
\hat x_i=s(q_i-z).
$$

注意区分“打包错误”与“元数据变更”：把样例里第一个字节 `16` 改成 `1`，会触发 `parity_error`；但如果把合法的 `scale` 从 `0.5` 改成 `1.0`，打包一致性依然通过，只是反量化数值变成了另一组。后者需要靠手头的独立黄金预期重构值来抓错——工具的 `--self-test` 内置了这类黄金答案，而面对外部传入的 v1 JSON，工具手里没有原始浮点权重，因此只校验端点占比（无法反推源量化误差或完整 clamp 比例），`rounding` 字段也只作为调用方声明的合同记录。

反过来，如果有人同时篡改了 `codes` 和 `packed_bytes` 使两者彼此吻合，packing parity 照样通过——这正好印证了**“内部自洽性”和“来源真实性”是两回事**。实际生产中的 AWQ、QServe、NF4 或 [NVFP4/MXFP4]({% post_url 2026-11-08-nvfp4-mxfp4-format %}) 各自有专属码本、分组 scale 与张量排布，核对时需对接各自的物理协议。

## 6. logits 比较必须使用相同前缀和评分口径

对比基线模型与量化模型的输出分布时，必须给两者喂入**完全相同的已固定 token 前缀**，再比对同一位置预测下一 token 的 logits——这就是 **teacher forcing（教师强制）**。如果放任两个模型各自自由自回归生成，只要某一步采样分岔，后面两边的上下文就已经截然不同，再拿“第 10 步的 logits 差”当成量化误差就完全失去了意义。

对已对齐的一行 logits，设基线与量化模型在温度 1 下的概率分布分别为：

$$
p=\operatorname{softmax}(\ell_{\mathrm{ref}}),
\qquad
q=\operatorname{softmax}(\ell_{\mathrm{quant}}).
$$

本文采用方向明确（以基线 $$p$$ 为参考分布、单位为自然对数 nats）的 KL 散度：

$$
D_{\mathrm{KL}}(p\Vert q)
=\sum_jp_j(\log p_j-\log q_j).
$$

**KL 散度**与 **top1 一致率**各看一面，最好同时盯紧：有时两者 top1 选出的最高概率词一样，但次优词的概率分布已经严重走样（KL 会报警）；反之，当第一名和第二名原本极其接近（margin 很小）时，极微小的量化抖动就可能翻转 top1（工具对并列最大值统一取最小索引，避免两侧 tie-break 不同引发假差异）。

计算 KL 散度时有两个经典的数值陷阱，配套工具都做了专门处理。

**陷阱一：极端 logits 下的 $$\log 0$$**。绝不能先 `softmax` 把极小概率下溢成 0 再取对数，而应直接在对数域算稳定的 `log_softmax`。例如基线 logits 为 `[0, 0, -1000]`、候选为 `[0, -1000, 0]` 时，虽然 `exp(-1000)` 在 binary64 下已下溢为 0，但 `log_softmax` 仍能精确给出有限对数概率，算得 KL 约为 `500 nats`（不需要靠随意截断概率来凑数）。

**陷阱二：近乎相同分布下的正负抵消**。当 $$p$$ 与 $$q$$ 极其接近时，直接累加有正有负的 $$p_j(\log p_j-\log q_j)$$，可能因浮点舍入抵消算成负数！配套工具利用归一化概率满足 $$\sum_j(q_j-p_j)=0$$ 这一恒等式，把 KL 改写为等价的逐项非负形式：

$$
D_{\mathrm{KL}}(p\Vert q)=\sum_j\left[p_j\log\frac{p_j}{q_j}+q_j-p_j\right].
$$

因为对任意正数恒有 $$p_j\log(p_j/q_j)+q_j-p_j\ge 0$$，配合 `expm1` 与零附近的泰勒级数展开并在对数域组合加权项，既从根源消除了算成负 KL 的问题，又避免了极小概率下溢丢失可表示的乘积项（下文极简教学脚本展示常规公式，真实边界保护都在 `quantization-acceptance.py` 中实现）。

同样记住边界：工具只负责按合同校验传进来的矩阵和 mask；两个模型是否真的用了同一个 tokenizer、相同前缀、相同位置编码与对话模板，必须由上游导出与评测流水线留档证明。

## 7. PPL 最关键的是实际评分了多少目标

困惑度（Perplexity，简称 **PPL**）衡量语言模型在真实目标 token 上的平均“惊讶程度”。对所有实际参与评分的有效目标集合 $$\mathcal S$$，PPL 定义为总负对数似然（NLL）除以有效目标数再取指数：

$$
\mathrm{PPL}
=\exp\left(
\frac{\sum_{t\in\mathcal S}-\log p(x_t)}{\lvert\mathcal S\rvert}
\right).
$$

按定义，跨样本或跨窗口汇总时，必须分别累加**总 NLL** 与**有效目标总数 $$\lvert\mathcal S\rvert$$**，最后再除一次并取指数——切忌把各个窗口的 PPL 直接算术平均，也切忌对不同有效长度的 batch mean loss 做不加权平均。

算一个极简例子就能看出差距：假设第 1 个 batch 仅评分 1 个有效 token（平均 NLL 为 $$\ln2$$），第 2 个 batch 评分 3 个有效 token（平均 NLL 为 $$\ln4$$）：
- **按有效 token 加权（正确）**：$$\exp\left(\frac{\ln2+3\ln4}{4}\right)=2^{7/4}\approx 3.3635856610$$；
- **直接平均两个 batch loss（错误）**：$$\exp\left(\frac{\ln2+\ln4}{2}\right)=2^{3/2}\approx 2.8284271247$$。

模型本身一丝未动，光汇总口径写错就差出了 0.53 的 PPL！

### 先对齐目标，再直接数 mask

在自回归 CausalLM 中，`logits[:, :-1]` 用来预测错开一位的 `labels[:, 1:]`。统计有效目标数时，最稳妥的写法是**直接数移位后的 `labels[:, 1:]` 里有多少非忽略项（`!= -100`）**，而不要想当然地写成“原 `labels` 有效数减去 batch size”。

看下面这两行带 `-100` 忽略标记（例如前缀上下文或末尾 padding）的 labels：

```text
[-100,    2,  3, -100]
[-100, -100,  3,    4]
```

移位丢掉第 0 列后，两行留下的有效目标各有 **2 个**；但如果机械地对原始有效数每行减 1，就会错算成每行 **1 个**！在做长文本滑动窗口（stride）评测时，窗口前部只作上下文不计分，第 0 列几乎总是 `-100`，这种机械减法极易悄无声息地算歪 PPL。[Transformers 4.55.4 的 PPL 文档](https://github.com/huggingface/transformers/blob/v4.55.4/docs/source/en/perplexity.md) 讨论了 tokenizer、上下文与 stride 对 PPL 的影响，实际计数务必以移位后的有效 mask 为准。

为彻底杜绝移位歧义，配套工具要求输入 JSON 在导出阶段就已把每一行 logits 与它要预测的 next-token target 一一对齐：输入 $$N$$ 行就按 $$N$$ 行算，不再二次 shift（因此 $$N=1$$ 且 `mask=[true]` 就是 1 个评分目标），且 KL、top1 与两侧 NLL/PPL 严格共用同一批 `mask=true` 的行。

<!-- example: quantization-acceptance-logits-mask-and-ppl -->
```python
import math

def log_softmax(row):
    peak = max(row)
    shifted = [x - peak for x in row]
    normalizer = math.log(math.fsum(math.exp(x) for x in shifted))
    return [x - normalizer for x in shifted]

ref, cand = [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 2.0]]
targets, mask = [0, 0], [True, False]
selected = [i for i, keep in enumerate(mask) if keep]
kls, nlls = [], []
for i in selected:
    lp, lq = log_softmax(ref[i]), log_softmax(cand[i])
    kls.append(math.fsum(math.exp(p) * (p-q) for p, q in zip(lp, lq)))
    nlls.append(-lq[targets[i]])
assert len(selected) == 1
assert kls == [0.0]
assert math.exp(math.fsum(nlls) / len(selected)) == 2.0

lp, lq = log_softmax([0, 0, -1000]), log_softmax([0, -1000, 0])
stable_kl = math.fsum(math.exp(p) * (p-q) for p, q in zip(lp, lq))
assert math.isclose(stable_kl, 500.0)

labels = [[-100, 2, 3, -100], [-100, -100, 3, 4]]
shifted_counts = [sum(t != -100 for t in row[1:]) for row in labels]
blanket_counts = [sum(t != -100 for t in row) - 1 for row in labels]
assert shifted_counts == [2, 2] and blanket_counts == [1, 1]
weighted_ppl = math.exp((math.log(2) + 3*math.log(4)) / 4)
wrong_ppl = math.exp((math.log(2) + math.log(4)) / 2)
assert math.isclose(weighted_ppl, 3.363585661014858)
assert math.isclose(wrong_ppl, 2.8284271247461903)
print("scored targets / KL / PPL:", len(selected), kls[0], 2.0)
print("stable extreme-logit KL:", stable_kl)
print("shifted / blanket counts:", shifted_counts, blanket_counts)
print("weighted / unweighted PPL:", weighted_ppl, wrong_ppl)
```

需要牢记，KL 与 PPL 都属于语言建模代理指标，不能直接代替端到端问答质量：平均 PPL 持平仍可能掩盖数学推理、长文本抽取、代码生成或 JSON 结构化输出上的显著滑坡，而且一旦更换 tokenizer 或对话模板，PPL 之间就失去了横向可比性。

## 8. 真实 GPU 内核需要另一份执行证据

CPU 数值与打包合同通过之后，下一步才是在目标 GPU 上验收真实的压缩核函数（packed kernel）。这一步需要锁定 GPU 型号、驱动、CUDA、后端库版本、矩阵形状、输入 dtype、分组参数与具体内存布局，并依次核对四件事：

- **算子精度与真实命中**：先将目标低精度内核的输出与“同一量化数据的高精度参考计算”逐项对齐，确认实现无误；同时通过后端准入条件检查与底层性能剖析（profiler trace），核实到底有多少层、多少次调用和多少耗时真正命中了目标 INT4/FP4 内核，多少落入了浮点 fallback（注意区分按层数、调用次数和耗时分别统计的覆盖率分母）。伪量化 Q/DQ 后接浮点 Linear 只能验证数值分布，不能拿来汇报低精度 GEMM 的加速收益。
- **异步计时与多卡同步**：单卡计时前先做充分预热（warmup），将冷启动、JIT 编译与稳态执行分开记录。由于 CUDA 算子异步发射，用主机端 wall-clock 计时必须在起止点同步参与计算的设备；若在依赖明确的 CUDA stream 上使用 CUDA Events，需清楚它测的是 GPU 端算子耗时而非客户端 HTTP 端到端延迟。涉及多卡或张量并行（TP）时，必须同步全部参与设备、ranks 与集合通信的完成边界。[PyTorch 2.8 CUDA 异步执行与 stream 说明](https://github.com/pytorch/pytorch/blob/v2.8.0/docs/source/notes/cuda.rst)
- **计时范围与声称收益对齐**：如果结论声称量化带来了净加速，动态激活量化、权重量化解包、后处理（epilogue）乃至跨卡通信都必须包含在计时区间之内；而权重磁盘加载、下载、打印或拷贝回 CPU 等无关开销则应剥离出稳态计时。
- **显存分账与进程隔离**：区分活跃张量占用（`allocated`）、分配器预留（`reserved`）、各阶段峰值与整个进程显存（`torch.cuda.empty_cache()` 只归还闲置缓存块，不会释放仍在使用的张量）。对比基线与量化模型显存时尽量使用独立进程，避免两套模型共存污染峰值。[PyTorch 2.8 显存管理说明](https://github.com/pytorch/pytorch/blob/v2.8.0/docs/source/notes/cuda.rst)

配套的 CPU 工具刻意不覆盖这一关，也不包含任何 GPU 耗时或显存数据——这些证据必须在目标硬件上按上述规范实测归档。

## 9. 任务质量与服务收益要分别收口

走到最后两关，我们需要分别把**业务任务质量**和**线上服务收益**闭环。

### 任务质量评测

跑真实任务基准（如固定版本的 [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/452749513f817315042df9286241a61051392470/docs/interface.md)）时，留存完整配置（任务清单、few-shot 数、batch 大小、对话模板、采样参数、model 参数）以及逐样本输出日志，远比只贴一张总分截图更有工程价值。结果缓存必须按不可变模型产物哈希隔离，防止量化实验误读到基线缓存；小样本 `--limit` 仅适合快速冒烟（smoke test），不能替代全量基准。

通过阈值应当在**看到量化结果之前**结合业务风险预先拍板——世上不存在放之四海而皆准的“cosine 0.99”或“PPL 涨 1%”万能安全线。一旦某个细分任务掉点，保留下来的异常样本与精确前缀就是回到前面几关定位具体层误差或 KV 误差的钥匙。

### 在线服务收益与回滚预案

服务端压测必须固定请求到达过程、输入/输出长度分布、并发度、KV Cache 策略、调度器与并行拓扑，尤其要把两类收益拆开验证：
1. **固定相同并发与工作集**：检验单请求延迟究竟快了多少；
2. **固定高带宽显存（HBM）预算**：检验省出来的显存能否减少 KV 驱逐（eviction）、撑起更大并发 batch，从而拉升整机吞吐（即便单个小矩阵算子本身延迟未降，系统吞吐仍可能显著受益）。

核心延迟与吞吐指标也须统一数学口径。

**TTFT（Time To First Token，首 token 延迟）**：从客户端口径计为发出请求到收到首个 token 的总耗时，涵盖排队、传输与 prefill。

**TPOT（Time Per Output Token，单输出 token 平均耗时）**：对输出 token 数 $$n>1$$ 的请求，定义为：

$$
\mathrm{TPOT}=\frac{t_{\mathrm{last}}-t_{\mathrm{first}}}{n-1}.
$$

当请求只输出 1 个 token（$$n=1$$）时，TPOT 未定义，应单独分桶统计，切勿填 0 拉低均值；流式返回若每个 chunk 打包了多个 token，chunk 到达间隔也不等于逐 token 间隔。

**SLO 达标率与有效吞吐（goodput）**：汇报服务等级目标（SLO）达标率时须明确分母口径及超时/失败请求处理方式。“单位时间内满足 TTFT/TPOT 目标的完成请求数”单位是合格请求数/秒，不同于纯 token/s；而 [DistServe v3 引言](https://arxiv.org/html/2401.09670v3) 定义的 **per-GPU goodput**，指的是在给定 SLO 达标率约束下、单卡所能承载的**最大请求到达速率**，需要扫描不同压测负载（offered load）寻找边界拐点，不能拿单次定负载压测的合格完成数/秒直接画等号。

最终服务报告应同时列出超时率、错误率、未完成请求数、P50/P95/P99 尾延迟、重复压测次数及对应负载区间。

在真正放量切换前，还必须**预先制定并演练回滚方案**：写清触发暂停灰度或切回基线的硬指标（如线上拒答/乱码率跃升、错误率超限或 P99 突破 SLO）；线上始终保留一份不可变、验证过的基线模型及其配套 tokenizer、配方与推理引擎版本；回滚切流后立刻复检服务健康与核心指标，同时把失败的量化产物、异常输入和日志封存留档供事后根因排查。（这是上线前由部署体系落实并演练的运维流程，不属于本 CPU 校验脚本的职责范围。）

## 10. 一个可信的结论应带着作用域

回头看配套 CPU 工具的输出设计：它始终显式列出 `input_sha256`、各组计算结果、`verified_scope`（已验证范围）与 `unverified`（未验证清单）；缺省组标为 `skipped`，脏数据或越界算术直接报错，全部通过也依然保留顶层 `incomplete` 状态。这并非对结果吹毛求疵，而是为了用机器契约防止“一关绿灯被过度解读为全链路合格”。

一份真正站得住脚的量化上线结论，应当像这样带着清晰作用域：“在指定模型 revision、评测集、上下文长度与硬件配置下，浮点图改写与低精度内核 parity 验证通过，目标任务回归处于预设容忍线内，且服务在指定负载区间下达成 SLO 与吞吐目标。”把这些前提条件原原本本留着，远比一句空泛的“4-bit 无损等价”可靠得多。

从第一篇 [量化数值基础]({% post_url 2026-01-10-quantization-numerical-foundations %}) 一路走到这里，数值编码、补偿与旋转算法、低精度硬件格式和工程验收已经首尾相接，拼成了一条完整且可检验的闭环。真正有价值的验收，不是给模型盖一个笼统的绿色对勾，而是清清楚楚地知道：**哪些主张已有确凿证据、哪些故障能被稳定复现，以及还有哪些关卡尚待落锤。**

## 参考资料

- 配套 CPU 验收脚本：[quantization-acceptance.py](https://github.com/Charlestar/Charlestar.github.io/blob/master/scripts/quantization-acceptance.py)。
- [PyTorch 2.8 Reproducibility Notes](https://github.com/pytorch/pytorch/blob/v2.8.0/docs/source/notes/randomness.rst) 与 [CUDA Semantics & Memory Management](https://github.com/pytorch/pytorch/blob/v2.8.0/docs/source/notes/cuda.rst)。
- [Python 3.13 json 模块文档](https://docs.python.org/3.13/library/json.html)。
- [ONNX QuantizeLinear opset 13](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html#quantizelinear-13)。
- [Hugging Face Transformers v4.55.4 Perplexity 文档](https://github.com/huggingface/transformers/blob/v4.55.4/docs/source/en/perplexity.md)。
- [EleutherAI lm-evaluation-harness 接口文档（固定提交）](https://github.com/EleutherAI/lm-evaluation-harness/blob/452749513f817315042df9286241a61051392470/docs/interface.md)。
- [Zhong et al. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (v3)](https://arxiv.org/html/2401.09670v3)，per-GPU goodput 定义。
