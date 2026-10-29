# FACADE 图示科学逻辑核验

依据：用户指定 PDF 的 III.A–D，公式 (1)–(5)，以及 IV.A Experimental Setup。PDF 文本仅作为内容依据。

## 已核对

- III.A、公式 (1)：固定注入位置 g；Q/V projections；ΔW=sBA=Σ_i c_i，c_i=s b_i a_i^T，s=α/r。图中为简洁省略 c、a、b 的 t,g 下标，逐 g、逐新原子的重复标记恢复这一上下文。三个小圆只是 rank-one 原子的示意，不代表 rank=3。
- III.B、公式 (2)–(3)：FIFO 仅含已观察训练输入；收集当前位置 X_{t,g}，对新、shared、candidate 原子重新测量；响应为 s(X_{t,g}a_u)b_u^T。均值与总体标准差沿展平后的 batch×token 样本维计算，然后拼接并用 max(L2 norm, ε) 归一化。不是将新签名与历史缓存签名直接比较。
- III.C、公式 (4)：匹配限制在同一 g；先 shared，失败才 candidate。候选来源用 k<t 表明，禁止同任务自确认。候选晋升保留既有候选 v；源任务与当前任务都引用 v；源任务 P_{k,g} 中对应项移除，替换为共享引用，当前新原子不另存。图中没有平均、参数融合或共享原子再训练。
- III.D、公式 (5)：推理只使用 R_{t,g} 选中的 S_g 和保留的 P_{t,g}。Components 为支持全部已学习任务的共享/私有适配器存储组件数，并非单输入激活组件数，也不包含候选缓存、probe、backbone 或 heads。
- IV.A：task-incremental，测试时 task ID 已知并选择相应 head 和适配器存储；不是 task-agnostic / class-incremental。图未加入 task-ID predictor、gating 或控制闭环。

## 作者需确认的实现歧义（图中不作假设）

1. III.B 没有明确收集 X_{t,g} 时启用哪套上游适配器、是否开启 temporary LoRA，以及测量的 eval/dropout 配置。图只规定所有待比较原子使用同一组当前激活，不指定该配置。
2. III.C 没有明确候选晋升后从 C_g 删除、标记失效还是保留缓存条目，也未规定 candidate/private 的物理存储是复制还是引用。图仅表达晋升与部署去重，不假定缓存生命周期或物理实现。
3. 多个匹配并列时的 tie-breaking、同一 g 内原子处理顺序，以及同一共享原子被多次命中时的系数处理未详细展开。图按 R_{t,g}⊆S_g 的集合语义画引用，不另造权重或重复计数规则。

## 布局及验证记录

- 从零设计；画布 1140×1000；固定三列 x=20–270、290–830、850–1120。算法主链按训练→同激活测量→shared 判断→candidate 判断→private 保留展开；两个 Yes 分支位于判断右侧。
- PDF 物理尺寸约 180×157.9 mm。正文 18 单位约 8.06 pt，辅助文字 16 单位约 7.16 pt，标题 20 单位约 8.95 pt。
- 技能 check_layout.py --strict：46 顶点、22 连接器，FAIL 0 / WARN 0。
- 第一轮渲染 work/round1.png：检查文字、公式、对齐和遮挡。发现上下标间距与集合符号字体问题，已调整上下标排版并以等义短语替换集合符号。
- 第二轮渲染 work/round2.png：复查所有箭头方向、Yes/No、shared 优先、k<t、晋升后的源任务私有项替换和双任务共享引用；检查训练/推理隔离以及无 probe/candidate 推理连线。未发现穿框或交叉箭头。
- 当前环境没有 draw.io 命令行。可编辑 draw.io 与矢量 PDF 由同一绘图脚本、坐标和文本生成；PDF 使用嵌入字体，PNG 从 PDF 渲染。两轮检查针对该矢量渲染，未声称做过 draw.io 原生导出检查。draw.io 原生打开后的字体细节可能随应用环境变化。
- 所有生成文件与中间文件均位于 F 盘，未安装新依赖。复现入口：work/build_diagram.py；使用系统已有字体和现有 PDF 库。
