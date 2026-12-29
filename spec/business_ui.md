# 业务工作台界面设计指引（TODO 1.13）

依据 [需求 6.3](./llm_training_data_preparation_requirements.md)、[前端说明](../frontend/README.md)、`frontend/src` 实码与脱敏核验记录整理。本文只约束新增/改动业务页；已执行的只读核验与组件回放范围见第 5 节，不替代完整登录态、角色、辅助技术与真实视口验收。OpenUI 接入、当前不挂载 Lang Renderer 与无障碍基线的待签收决策见 [阶段 0 决策记录](business_decisions.md) 0.7 及 [机器记录](business_decision_records.json) 的 `DEC-0.7-OPENUI`。

## 1. 已核实的接入事实

| 项 | 现状（仓库可复核） | 边界 |
|---|---|---|
| OpenUI React UI | [package.json](../frontend/package.json) 锁定 `@openuidev/react-ui@0.20.6`；[main.jsx](../frontend/src/main.jsx) 及各业务组件直接引用 Button、IconButton、Input、TextArea、Label、FormControl、Select、Table、Tabs、Tag、Callout 与 `styles/index.css` | 业务页控件与外观以此为准；不要另起按钮/表格/标签样式体系 |
| OpenUI Headless | `@openuidev/react-headless@0.20.6` 由 [lockfile](../frontend/package-lock.json) 作为 `@openuidev/react-ui` 的 peer 解析安装；[package.json](../frontend/package.json) 与 `frontend/src` 均无直接声明或 import | 属于锁定 peer 依赖，不等于页面已直接接入其 API |
| OpenUI Lang | `@openuidev/react-lang@1.3.0` 作为 `@openuidev/react-ui` 的 peer 在 [package.json](../frontend/package.json) 与 lockfile 中固定；业务页未直接 import，OpenUI Lang Renderer 未挂载到业务页（见[前端说明](../frontend/README.md)） | 当前生成流程是固定 React 表单，不新增 Lang 渲染依赖 |
| Radix Dialog | `@radix-ui/react-dialog@1.3.4` 由 [main.jsx](../frontend/src/main.jsx) 的 `Modal` 统一封装，提供标题/描述与焦点管理 | 新对话框复用 `Modal`，不绕开封装另建弹层 |
| Cytoscape | `cytoscape@3.35.1` 在 [GraphNeighborhood.jsx](../frontend/src/GraphNeighborhood.jsx) 内按需加载，仅用于关系网络画布 | 画布是辅助视图；关系列表与详情为可读、可聚焦的主路径，不把画布当作唯一操作入口 |
| 来源与分块组件 | [GraphEvidenceSource.jsx](../frontend/src/GraphEvidenceSource.jsx) 统一来源元数据/定位/摘录与按需完整分块；[graph-review-evidence.js](../frontend/src/graph-review-evidence.js) 集中校验证据与分块响应；[ChunkPreviewSummary.jsx](../frontend/src/ChunkPreviewSummary.jsx) 展示分块长度摘要与异常筛选 | `1ef441c` 来源元数据由双书/浏览器核验覆盖；`43ba907` 摘要与异常筛选已纳入 `a114c25` 隔离只读预览核验（第 5 节）；`4070750` 集中校验仍仅前端单测覆盖，浏览器未点击完整分块 lookup |
| 工具插件区别 | Product Design 仅用于历史流程评审（[TODO 1.13](./business_implementation_todo.md)，历史记录）；Playwright 依赖不在 `frontend/package.json`，已记录浏览器核验使用外部临时脚本并只将脱敏输出放在被忽略的 `output/playwright/` | 二者是设计/核验工具，不是应用运行依赖；仓库未发现 Figma 设计源或连接配置，不声称已接入 |

## 2. 页面骨架、主题与信息密度（已有约定）

- 骨架：左侧固定导航 236px；顶栏 53px；内容区 `min(1320px, 100%)`，内边距 25/28px；侧栏 8 个入口为工作台、场景库、文档与图谱、数据生成、审核与评分、数据集导出、系统设置、帮助手册。
- 页面头用 `PageHeader`（eyebrow、标题、短说明、右侧主操作）；业务区用 `.panel`/`.page-panel`；长流程用 `.workflow-tabs`（文档与图谱、数据生成）分区，不堆叠说明文字，扩展说明放帮助手册。
- 审核页为队列/详情并排（`.review-workspace`，960px 以下单列）；详情内证据/答案与评分/审核双栏；文档详情为右侧抽屉，页面工作区左右分栏；导出页按筛选、预检、历史顺序排列。
- 问题审核（TODO 5.7）：队列提供审核状态、问题锁定（全部/已锁定/未锁定）与搜索筛选，行内标明“问题已锁定/已修订”；详情“问题”区在审核角色下提供问题文本、可选修订/锁定说明、保存修订与锁定/解锁按钮，保存后明确提示样本已重置为待审核，操作错误用 danger Callout 保留草稿，进行中禁用相关按钮；非审核角色只读展示当前问题、证据与权限说明。原始生成问题、问题修订记录（修改前/修改后/操作者/时间/说明）及审核记录（状态/操作者/时间/原因）使用可折叠 `<details>` 展示；问题锁定后禁用编辑但不影响证据回看与人工接受/拒绝。
- 批量审核（审核页队列）：只有当前可见、已授权且带内容修订令牌的“待审核”样本可勾选，最多 20 条，不提供跨未加载页面的“全选”；已有 DPO 偏好对的样本只在单项流程处理。筛选、搜索、翻页或会话变化会清空或收缩选择；批量批准/拒绝逐条串行复用单样本审核请求并携带该行令牌，拒绝需共享原因，两种操作均需人工确认。每条独立提交与审计；界面逐条显示并汇总已完成、被拒绝、无权限、结果未知和剩余条数，不自动重试；401 或退出登录后不再发起后续写入，结算后重载队列与详情。
- 主题色来自 [styles.css](../frontend/src/styles.css) 变量：`--ink #202a2d`、`--muted #637073`、`--line #dce4e0`、`--surface #fff`、`--teal #087f76`、`--amber #a75e13`、`--red #b54343`、`--blue #386a9b`；页面底色 `#f2f5f3`。
- 密度：正文/表格多为 11–12px，长答案与证据正文 13px；面板圆角 5–7px；间距以 4/6/8/12/16px 为主；长文本用 `overflow-wrap:anywhere` 防溢出；长文件名/长标题不得压缩列宽到不可读，须保留最小可读宽度并允许换行；不要把说明性段落塞进表格主列。

## 3. 复用组件与表单约定

- 现有复用：`Field`（FormControl+Label+控件）、`DropdownField`（OpenUI Select）、`DataTable`/`EmptyRow`（OpenUI Table）、`StatusTag`（状态文案到 Tag variant 的集中映射）、`JobProgress`（进度/取消/事件）、`Modal`、`DocumentExportPolicy`、`ScenarioInstanceFields`、`GraphEvidenceSourceMeta`/`GraphEvidenceExcerpt`、`GraphResolutionDetails`、`GraphEndpointCorrection`、`ChunkPreviewSummary`。
- 来源元数据（`1ef441c`）：`GraphEvidenceSourceMeta` 展示来源标题、页码或结构简表；单定位直接展示，多定位以紧凑 `<details>` 汇总数量并逐条展开定位（字符区间注明原始 0 起始、右开偏移）；`GraphEvidenceExcerpt` 默认最多 140 字并附截断说明，完整分块仅在显式操作后经 `/documents/{id}/chunks/lookup` 加载，区分加载/失败/过期状态并支持重试，不自动拉取原文或页面图像。
- 完整分块校验（`4070750`）：`graph-review-evidence.js` 统一校验证据引用及分块响应（文档/分块 ID、无重复/额外/缺失、`text_sha256` 一致、任意顺序映射、多证据复用查询、跨文档相同分块 ID 隔离），每批 ≤100、并发 ≤4；失败不展示原始响应文本，陈旧响应不得覆盖当前选择。
- 分块预览摘要（`43ba907`）：`ChunkPreviewSummary` 基于已保存快照或分块预览的活动配置，按 Unicode 码点统计完整展示列表的片段数、最短/中位/最长、实际重叠范围及低于最小/超过最大/异常数量；仅在存在异常时提供“仅看异常/恢复完整列表”，筛选保持原顺序与分页，历史缺少阈值时不编造异常。
- 管理员纠错与解析记录：`GraphResolutionDetails` 按需请求解析/归并记录，候选 UUID 仅作候选、不等于确认，历史缺失返回不可用；`GraphEndpointCorrection` 仅管理员可见，初始折叠、展开前不发请求，展开后单次限定范围 GET 展示修订/指纹/历史，拆分或合并需选择有效目标、填写原因并进入二次确认，取消不得产生写入。
- 图谱邻域交互（`d71ecd5`；离线真实组件回放边界见 [验证记录](document_graph_validation.md) 第 5.6 节，不是业务走通）：选中关系时在画布下方显示“源实体 → 关系名 → 目标实体”文本行（名称回退关系 source/target 名称）；工具栏“关联视图缩放”组提供带中文 `aria-label`/`title` 与可见焦点的缩小/放大 `IconButton`，围绕选中实体、选中关系中点或视口中心按图 `minZoom`/`maxZoom` 有界缩放（步长 0.25，当前 <1 放大至少到 1.2），保留“适应画布”“重置视图”；窄屏缩放按钮 36px。
- 筛选与表单：搜索/范围输入用 OpenUI Input；审核状态用 Select；“数据集导出”的多选筛选当前为原生 `select[multiple]`（带 `aria-describedby`），若统一为 OpenUI 控件需另做可访问性与窄屏验收。表单提交必须有提交中禁用态与失败 Callout；外部模型提交（评分、生成等）保留确认语义。
- 图谱检索条数：检索工具栏提供“每页条数”选择（10 默认 / 20 / 25，25 为后端 `limit` 上限）；已有结果时改选会按相同图谱范围、主题和筛选重新检索，未检索时只影响下次检索。关系数达到所选上限时显示“结果达到本次上限”提示，说明可能还有更多结果并建议调大条数或缩小范围/筛选，不把当前页当作完整结果。
- 加载/空/错误：列表页统一区分“加载中”（`.loading-state` 或表格行占位）、“无匹配/无数据”（`.empty-state` 或空行）、“失败 + 重试按钮”（Callout danger + `.detail-error-row`）；禁止用空列表同时表达加载或失败。
- 状态映射：新增后端状态先补 `statusAppearance`，使用现有 neutral/info/success/warning/danger 语义；不要按页面各写一套中文标签。

## 4. 角色、异步与长来源披露

- 角色差异（已有约定）：`system_admin` 额外管理用户与角色；`data_admin`/`system_admin` 管理场景、图谱配置、审核发布相关管理员操作与导出撤销；`data_preparer` 可登记文档、评分、导出并在场景库实例化已发布场景版本（与 `data_admin`/`system_admin` 相同 API 角色），UI 不显示其不能执行的样本人工审核；`reviewer` 可审核样本/场景但不能写入文档或导出，也不能实例化场景；`read_only` 只读并显示只读 Callout。隐藏入口之外，服务端权限仍需校验。
- 异步状态：任务状态含 queued/running/retry_wait/succeeded/failed/cancelled 等；生成/入图/页增强等长任务通过轮询状态接口更新，不依赖长连接。直接单页视觉增强 API 同步执行；UI 提交一页或多页批量增强时进入后台队列异步处理并轮询。按钮在保存/提交/取消中使用禁用 + 进行中文案（如“正在提交…”），轮询错误单独显示且不清空已有结果；请求带序号/上下文校验防旧响应覆盖新选择。
- 长来源渐进披露：证据默认显示短摘录（[GraphEvidenceSource.jsx](../frontend/src/GraphEvidenceSource.jsx) 上限 140 字）；多定位折叠为 `<details>`；完整来源分块按需显式加载并可收起，加载/失败/过期有独立状态与重试；PDF 页面预览仅在请求页码后加载。沿用该模式，不默认拉取或展开全部原文。完整分块/页图像按钮存在且初始折叠不等于已点击验证。

## 5. 窄屏、键盘焦点与已执行的只读浏览器核验

- 窄屏（已有约定）：760px 以下侧栏转顶部横向滚动导航、表单两栏改单列、审核队列限高、文档抽屉全屏、表格横向滚动并固定首列；文档列表例外地取消 sticky 首列，改以移动最小列宽和长标题换行保留可读性（其他表格保留 sticky）。430px 以下导航改 4 列宫格。不得产生页面级横向滚动。移动端 `.sidebar-bottom` 在 ≤760px 按设计隐藏，顶栏退出按钮承担对应操作，不是缺失入口。
- 键盘/焦点：现有 `review-queue-item` 与指标卡有 `focus-visible`，Modal 走 Radix Dialog，图谱“查看关系证据”会聚焦并滚到关系详情。新增交互必须有可见焦点、可键盘触发、可读名称（IconButton 带 `aria-label`），不以 hover 作为唯一提示；展开/收起控件提供 `aria-expanded`/`aria-controls`，实时错误/加载使用适当的 `role="status"`/`alert`，动效遵循 `prefers-reduced-motion`。可滚动定位列表可能先于后续按钮获得真实 Tab 焦点，核验应按实际焦点顺序记录。
- **已执行的只读浏览器核验（2026-12-21，`output/playwright/graph-corrections-1221/report-desktop.json`、`report-mobile.json`、`mechanical-fixes.json`，代码快照 `1ef441c`）：** 桌面 1440×900 与移动 390×844 各 **132/132 项通过**、`failures=[]`，图谱范围 `cross-book-real-repeat-1221`；前置验证脚本报告为原 29 项 + 4 项额外 API 检查共 33 项通过且未修改。覆盖登录后的图谱查询、管理员可见授权名次与 RRF 分数、共享实体及两书文档、证据摘录/多定位键盘折叠与展开、按需解析记录、显式“查看关系证据”焦点、管理员纠错面板懒加载/历史/修订与指纹、拆分/合并确认文案与零写入、无页面级横向溢出/控制台/HTTP/页面/外部请求错误。
  - **首次失败为脚本问题：** `initial-failed/` 保留首次运行报告和截图（桌面 6 项、移动 7 项失败，移动多 1 项侧栏检查）。`mechanical-fixes.json` 记录修正的三类临时脚本假设：Chromium 141 中闭合 `<details>` 的后代仍有非零布局框，可见性检查需排除 `details:not([open])` 后代；真实 Tab 从 summary 先进入可滚动 `<ol class="graph-evidence-locator-list">` 而非直接到“查看引用原文页”按钮；移动端 `.sidebar-bottom` 按设计隐藏，应按视口检查可见侧栏或顶栏退出按钮。产品行为本身正确，脚本修正后才得到 132/132。
  - **真实键盘范围：** 每个视口 `focusAudits` 共 16 条，仅 6 条为真实 Tab/Shift+Tab 记录（4 条 `real-tab-traversal` + 2 条 `real-shift-tab-return`），且仅覆盖证据定位 summary/定位列表；另有 9 条 Tab 后程序聚焦、1 条直接审计（`activeFocusVisibleCount=15`）。不能把这 16 条都记作纯真实键盘遍历。
  - **只读与确认边界：** 全程仅 1 次隔离 bootstrap 登录 POST 和隔离数据只读 GET（10 次 API 请求）；纠错面板展开后才发出单次限定范围 GET，拆分/合并只到二次确认后取消，**未点击确认提交或写入**；未触发复核、生成、导出、实例化；“查看引用原文页”和完整来源切换仅核对存在/初始折叠/不自动加载，**未点击加载完整分块或页面图像**，未发出分块查询 POST。
  - **截图不可共享：** 报告已递归脱敏凭据且不含令牌、请求头、Cookie、原文全文或关系事实文本；截图仅视口范围并遮罩临时账号、登录字段和侧栏身份信息，但仍显示业务界面内容（标题、关系文本、摘录预览等），不得作为可公开共享的截图。
- **分块策略只读浏览器核验（`a114c25`，`output/playwright/chunk-profiles-final-1221/report-{desktop,mobile}.json`）：** 1440×900 与 390×844 各 **69/69 通过**，760/800/960 宽度控件均在内容区/视口内、无页面级或抽屉/面板横向溢出；超宽表仅 OpenUI `.openui-table-container` 内层滚动（390 时内宽 357/内容 835、`maxScrollLeft=478`，外层 359/359）。仅 1 次隔离登录 POST、3 次只读分块预览 POST（含额外异常参数预览）与只读 GET；无采用/入图/写请求、未发 chunk lookup、无外部/HTTP/控制台/页面错误；真实键盘覆盖顺序/可见焦点/Enter 预览，未点击采用；参数 253/256/0 的预览出现 6 条低于最小异常并验证筛选/恢复正常列表。仅到预览，不代表全流程通过；`41f0930` 无标签与 `77f1772` 移动端 837/362 裁切已分别由 `77f1772`、`89e6b08` 修复；超长文件名文档列表行操作不在该通过范围，处理见第 5.7 节；脱敏截图仍含界面内容，不可共享。详见 [验证记录](document_graph_validation.md) 第 5.5 节。
- **`d71ecd5` 图谱邻域组件离线回放（`output/playwright/graph-readable-1221/after/layout-replay.json`）：** 1440×900 与 390×844 各 12/12 通过（24 项检查全真），同长度脱敏双书真实拓扑 12 实体/10 边，初始/适应/重置每轮 66 对节点标签无交叠/越界。移动初始 zoom 0.204–0.272，12px 标签有效约 2.45–3.26px，整体缩略图仍依赖选中关系行和放大；14px 选中关系行、程序定位起点后真实 Tab/Shift+Tab/Tab/Enter 放大、放大后节点 ≥14.4px/边 ≥12px、焦点居中、无横滚或请求/控制台错误。首次因在 OpenUI 120ms 焦点描边过渡起点测量失败，`attempt-1-failed/` 与 `correction-basis.json` 保留原因，等待描边稳定后完整复跑；仅为离线真实组件回放，非业务走通，也不覆盖完整页面、会话恢复浏览器或文档列表长标题/行操作（见第 5.7 节），详见 [验证记录](document_graph_validation.md) 第 5.6 节。
- **任务隔离与文档列表核验（`b257998`，`output/playwright/job-session-1221/` 九份脱敏报告）：** 隔离 API 60/60；文档列表 1440/390/320/760 各 81/81（首列 360/240/220/240px，长名区域 312/196/173.6/196px，长名 3/4/4/4 行、普通名均 1 行，表格内横滚 0/511/561/147px，页面无横溢）；取消 19/19、恢复双视口各 27/27、重提 23/23。浏览器仅真实 UI 登录 POST 与 GET，无写操作、未启 worker/模型，取消/重提仅在隔离数据 API；历史对照与完整边界见 [验证记录](document_graph_validation.md) 第 5.7 节。文档列表四宽度已覆盖，不等于文档详情/分块抽屉宽度验收；5.5 仅覆盖既有 1440/390/760/800/960 视口面板，不含 320 抽屉宽度。
- **上述核验未覆盖：** 完整 8 页登录流程与写操作；五类角色的按钮显隐与服务端一致性；读屏/辅助技术、对比度、200% 缩放、真实手机；浏览器实际点击完整分块与页图像后的加载/失败/过期重试（仅 API 侧校验，见验证记录 5.5）；文档列表四宽度只读几何已核验，但点击重提与真实用户完整写入仍未覆盖（见验证记录 5.7）；文档详情/分块抽屉宽度未单独测量；图谱邻域组件回放不代表业务走通（见验证记录 5.6）。

## 6. 待补验收与后续约定

- **仍需实测：** 完整登录态八页工作流（工作台、场景库、文档与图谱、数据生成、审核与评分、数据集导出、系统设置、帮助手册）；五类角色入口与只读提示；文档列表四宽度只读布局、长标题换行及取消/重提按钮可见性已有核验（见验证记录 5.7），但仍缺真实用户完整写入与点击重提；文档详情/分块抽屉宽度未单独测量；审核队列批准/拒绝、取消、失败恢复；Modal 焦点进入、Esc/关闭与关闭后焦点归还；长任务进度/取消/失败恢复；全页面 Tab 顺序；完整分块与页图像实际点击后的加载/失败/过期重试；导出/生成/纠错实际提交只在授权隔离环境或专门测试数据上进行，不在共享开发库执行。
- **可访问性与真实设备：** 键鼠/触屏、读屏/辅助技术、颜色对比度、200% 缩放、真实手机及 760/960px 全页临界布局尚无完整验收记录（文档列表 320/760px 只读几何结果见第 5 节，不代表全页或真实设备验收）。
- **工具约定：** 若将 Playwright 等自动化引入仓库，须先在依赖/工具链中明确来源，再补桌面/手机快照与键盘脚本；当前不安装新依赖，已记录的只读核验与组件回放使用临时脚本且不改 `package.json`。Product Design 评审、旧版截图和脚本首次失败报告都不能替代上述验收，也不能把第 5 节只读核验或组件回放扩展为正式环境、人工准确率或线上写操作验收。
