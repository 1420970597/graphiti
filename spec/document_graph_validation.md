# 文档与图谱验证记录（快照证据、真实 PDF/OCR 局限与检索基线）

本文只记录可追溯的脱敏统计、报告路径、已实现功能和验证边界，不包含书籍原文、真实配置、凭据、导出内容或测试产物。真实 PDF 语料、OCR/视觉输出和业务数据库只在本地保存，不提交到仓库。`.gitignore` 忽略的 `output/` 报告仅以行内代码引用，不作为仓库相对链接。

## 1. 结果与适用版本

| 范围 | 固定版本 | 核心结果 | 指向下文 |
|---|---|---|---|
| 干净快照隔离容器 | `876375c` | 单次 `make test`：根 1894 passed/12 skipped/99 deselected（PDF 17 passed），服务端 967 passed/1 skipped，PyArrow 39 passed。`make lint` 通过，额外 Neo4j 1 passed，前端 198 passed 且构建成功。 | 第 2 节 |
| 历史干净快照 | `e0225a6` | 曾单次通过 lint/test：根 1847/12/99，服务端 789/1，PyArrow 39，额外 Neo4j 1。仅历史对照。 | 第 2 节 |
| 隔离双书 2×2 页 | `1ef441c` | 33/33。3 episode/24 实体/40 关系/33 提及，重放不变。6 次搜索各 10 关系且顺序/证据签名一致，无人工复核。缓存 TTL 120 秒。 | 第 3 节 |
| 只读图谱浏览器 | `1ef441c` | 1440×900 与 390×844 各 132/132，全程只读。 | 第 4 节 |
| PDF 文本层、视觉、多格式 | 见 5.1–5.3 | 10 本 2795 页/20539 块/189 切片/1867 待视觉页。两页视觉复看仅统计。9 份多格式异常 490→0、50→0。 | 第 5.1–5.3 节 |
| 分块边界离线对比 | `41f0930`→`9f1bfd6` | 默认 189/189、低界 555/555。旧 156B 前缀剥离后逐字节一致。 | 第 5.4 节 |
| 分块 API、隔离副本、浏览器 | `a114c25` | API 270/270，损坏/错绑副本 32/32，双视口各 69/69。只到预览。 | 第 5.5 节 |
| 图谱邻域离线回放 | `41f0930`→`77f1772`、`d71ecd5` | 修后各 12/12。`d71ecd5` 各 12/12、24 项全真，移动标签约 2.45–3.26px。 | 第 5.6 节 |
| 任务隔离与文档列表 | `b257998` | `output/playwright/job-session-1221/` 九份报告：API 60/60；文档列表 1440/390/320/760 各 81/81（首列 360/240/220/240px，长名 3/4/4/4 行、普通名均 1 行，表格内横滚 0/511/561/147px，页面无横溢）；取消 19/19、恢复双视口各 27/27、重提 23/23。浏览器仅登录 POST/GET，无 worker/模型；历史对照见第 5.7 节。 | 第 5.7 节 |
| 全文索引排序与检索缓存 | `3150222`、`7b65142` | 同分排序/过滤与 150 个探测通过；历史定向检查，与第 2 节整仓单次全量分开。缓存 120 秒/最多 64 条；第 3 节 6 次实测均在 TTL 内，缓存过期和淘汰由 `server/tests/test_business_query_vectors.py` 单元回归覆盖。 | 第 3、8 节 |
| 检索基线 | 旧 trace、`cross-book-final-1221` | 单查询或小规模结构基线，非准确率或人工批准。 | 第 7 节 |
| 同事实双文档 provenance 验收 | 本次验收提交（基线 `c95cabe8`） | 真实 Neo4j + 确定性模型替身：共享事实合并为单边并保留两来源，受限读者仅见自身关系且不可见来源只计数，重放不变；服务端默认套件同容器 1695 passed/2 skipped（本文件按 `integration` 反选）。 | 第 10 节 |
| 导出边界合成回归 | `5a5459e0` | 新边界模块 23 passed；导出组合 145 passed；core datasets 308 passed；同代码 server 全量 1718 passed/1 skipped，core 371 passed/1 skipped/4 deselected。 | 第 6 节 |
| PDF 页图区域裁剪 | `a0503988` | 解析器 56 passed；路由 86 passed；区域坐标、旋转/裁剪框、像素上限、权限与摘要边界均有回归。 | 第 5.8 节 |

实现提交见第 6 节，未验收事项见第 9 节。界面约定见 [业务工作台界面设计指引](business_ui.md)，待办见 [业务实现 TODO](business_implementation_todo.md)。各节固定版本互不覆盖，不覆盖后续提交或工作区改动，不构成正式环境、人工准确率或线上写操作验收。

## 2. 干净快照隔离容器：`876375c` 单次 `make lint` / `make test` 与前端检查通过

`output/verification/root-chunks-clean-1221.txt`（2026-12-21 18:49–18:59 UTC，分支 `codex/business-container-guidance`）。

- **固定快照与隔离：** 快照 `876375ce7b0c59139fcc6ed6079a1edf0001a3b9`（树 `3fafc26...`，665 文件、13 MiB，无 `.env`/`.llm_config`/未跟踪 `server/tests/conftest.py`）。前后 HEAD 未变，既有修改未用于验证，`git diff --check` 为 0。复用 `graphiti-app-dev:latest`（未构建/拉取），仅起隔离 Neo4j 5.26.35（独立卷、无宿主端口、初始 0 节点/关系、堆 256m–512m、页缓存 128m、cgroup 1.5 GiB），未触碰 `graphiti-neo4j-1` 等。10 份 PDF 只读挂载 `/workspace/spec/舰队战术合集`（均 `%PDF-`、`ST_RDONLY` 真），`test_real_pdf_corpus.py` 收集 17 项。
- **静态：** `uv lock --check` 0（236 packages）；`make lint` 0（Ruff 通过，Pyright 0 errors/0 warnings），根与服务端 Pyright 0 errors，根 Ruff format 375 files，服务端 Ruff check/format 86 files 通过。
- **`make test` 单次完整执行：** 退出 0（234s），未拆分或掩盖退出码。

| 段 | 收集/选择 | 结果 | 跳过与边界 |
|---|---|---|---|
| 根段 | 2002 items，99 deselected，3 skipped，1903 selected | **1894 passed, 12 skipped, 99 deselected**（149.21s），含真实 PDF `test_real_pdf_corpus.py` 17 passed | 12 skipped = FalkorDB 驱动 9（`DISABLE_FALKORDB=1`）+ 3 个可选依赖收集跳过（gliner2、redislite、sentence_transformers）。99 deselected 为 integration 排除项。Neo4j 未禁用。 |
| 服务端段 | 967 items / 1 skipped | **967 passed, 1 skipped**（66.64s） | 跳过 `tests/test_live_falkordb_int.py`：`OPENAI_API_KEY` 未设置、FalkorDB 不可达，且标记 integration。 |
| PyArrow 数据集段 | 39 items | **39 passed**（0.63s） | 无跳过。 |

- **额外与清理：** `tests/driver/test_neo4j_search_tiebreak_int.py` 真实 Neo4j 集成排序 1 passed（2.31s）。10 项后端/静态检查退出 0，最终 PASS。快照含 `761b20e`、`27a6d59`、`cefcb5d`、`2887393`、`876375c`，边界见第 6 节。清理仅删本验证项目容器/网络/卷（`neo4j_test_data`、`app_test_data`、`business_dev_data`）、临时镜像标签/目录并恢复 `/tmp` tmpfs。原 `graphiti-neo4j-1` 等与 `root-clean-1221.txt` 未变，跳过未计通过。
- **前端容器（本地 `node:22-alpine`，无依赖安装）：** 只读复制宿主机 `node_modules`，不写工作区。Attempt 1 退出 1：测试 198/198 过，build 因 `cp -RL` 解引用 5 个内部相对 `.bin` 链接找不到 `cli.js` 失败。Attempt 2 退出 1：恢复 5 链接后测试 198/198、`vite build` 1851 modules/6.12s/dist 6 文件成功，但 BusyBox `find` 缺 `-printf` 使汇总退出 1。Attempt 3 退出 0：重新复制并恢复 5 链接（无 `/deps`），测试 198/198（0 fail/cancelled/skipped/todo，Node v22.23.3），build 1851 modules/5.87s/dist 6 文件/1.5 MiB；stderr 仅常规 `use client` 与 npm 更新提示，两败均为容器环境，未弱化断言。
- **历史对照：** `root-final-1221` 因 `tests/test_add_triplet.py` 契约不一致 4 failed；`root-postfix-1221` 并发编辑期间一次 `make test` 退出 2 的分段数据（根 1790 passed/12 skipped/98 deselected，服务端稳定复跑 737 passed/1 skipped，PyArrow 39 passed），`210a953` 后定向文件 46 passed 仅覆盖该文件；`e0225a6` 的 `root-clean-1221` 曾单次通过 lint/test（根 1847 passed/12 skipped/99 deselected，PDF 17 passed；服务端 789 passed/1 skipped；PyArrow 39 passed；额外 Neo4j 1 passed），仅对应 `e0225a6`。`root-chunks-clean-1221` 取代旧统计但只对应 `876375c`，不含其后改动；旧前端 `110 passed` 或浏览器记录不能当作本次覆盖。

## 3. 隔离双书 2×2 页端到端：`1ef441c` 33/33 通过

`output/verification/cross-book-repeat-1221.json`（2026-12-21T17:05:55Z 开始、17:10:18Z 更新，`isolated_real_two_book_verification`，`status=passed`）记录 `1ef441c` 双书验证。代码为 `1ef441ca63620059acca5ac330e16c49c7330156` 干净归档（无 `.git`，归档 SHA-256 `475ede8a...`，只读挂载），独立 Compose 项目 `graphiti-resolution-repeat`，新 Neo4j 卷、未发布端口，不改原始输入、开发或生产业务数据库。配置经 Compose `env_file` 就地引用且不记录值，无代理或响应改写。报告 `cleanup.status` 落盘时为 `pending`，不声称已证明清理完成。

- **输入、分页与 OCR：** 两份真实 PDF 摘录各 2 页。舰队为原书第 11–12 页文本页，无需 OCR。指南为第 39–40 页视觉页，真实模型 `deepseek-v4.1-flash` 增强，OCR completed、置信度 0.99；第 2 页首次失败后重试成功（`attempt=2`），两页最终完成。两书共 3 个 `recursive-boundaries-v2` 分块（舰队 1、指南 2）和 3 个 episode。
- **33/33 检查：** 原 29 项（20 图谱/摄取/重放/搜索 + 9 resolution）与额外 4 项 API 搜索检查全 true，`failed_checks=[]`、`failures=[]`。
- **重放与幂等：** 入图后与重放后均为 **3 episode、24 实体、40 关系、33 提及**，UUID 集合摘要不变。重复上传 409 并引用既有文档，相同幂等键返回原任务。完成后重放不再入图（舰队 1/1、指南 2/2 跳过，0 入图、0 新实体/关系），文档数 2。
- **归并与来源：** 共享实体 UUID `10dc76e9-76a7-4701-9ea0-dc9f6de9fb99`，两书各有 1 个提及 episode，最终 UUID 一致，后书指南有共享实体复用记录。3 个 episode 共 33 个实体解析条目、候选 UUID 列表 270 条（仅 UUID/ID），关系动作前后均 40 个 `created`，重放前后记录一致。**共享实体被两书提及或归并不能写成同一关系被两书共同佐证。** 指南有两条关系（`SUNK_DURING`、`PARTICIPATED_IN`），舰队有一条（`SANK`），三条 UUID 不同且各自只有单一文档来源，无同一关系多来源聚合。
- **检索与 6 次重复：** 搜索 1 次初始 + 5 次重复共 6 次，均在 2026-12-21T17:10:11Z–17:10:18Z 完成（单次 765–1906ms，总计约 7 秒）。每次 10 条关系（指南 6、舰队 4），`retrieval_rank` 连续 1..10，管理员可见 RRF 分数正有限且非递增，证据 SHA-256 均为合法小写摘要。10/10 证据有效，`unverified_source_count=0`，`evidence_review_present_count=0`，未人工复核/批准。6 次有序关系 UUID、证据签名 SHA-256 `91013666...` 一致。**TTL 局限：** 查询向量缓存 TTL 120 秒、最多 64 条，仅缓存校验后的向量，命中仍重验范围/复核/修订/来源。6 次查询均在约 7 秒内，均在 TTL 内；过期、淘汰与重新嵌入不在实测范围（过期/淘汰另有 `server/tests/test_business_query_vectors.py` 单元回归，见第 8 节）。
- **边界：** 仅两书各 2 页摘录的小规模结构/来源/排序验证，非全书、全语料、通用准确率、实体消歧或人工验收，不覆盖 `1ef441c` 之后提交或工作区改动，非正式环境或线上写操作验证。与第 5 节旧运行（`cross-book-final-1221` 20/20、`cross-book-resolution-1221` 28/29）数据、计数、排名不同，不能混写。

## 4. 只读浏览器复验：`1ef441c` 双视口各 132 项通过

`output/playwright/graph-corrections-1221/` 两份最终报告（桌面 1440×900、移动 390×844，图谱范围 `cross-book-real-repeat-1221`，快照 `1ef441c`）均 `status=passed`、132/132 为 true、`failedChecks=[]`。前置验证脚本为原 29 项 + 4 项 API 共 33 项通过，未修改。

- **首次失败与修正：** `initial-failed/` 保留首次报告和截图：桌面 6 项、移动 7 项失败（移动多 `loggedInSidebarVisible`）。`mechanical-fixes.json` 记录三者均为临时脚本问题而非产品/模型失败：①Chromium 141 中闭合 `<details>` 后代仍有非零布局框，脚本可见性判断未排除 `details:not([open])` 后代；产品初始闭合，Enter 展开/闭合 118（指南）/61（舰队）条定位，标签页码与 API 一致。②真实 Tab 从 summary 先进入可滚动 `<ol class="graph-evidence-locator-list">`，脚本误要求直达“查看引用原文页”按钮，后记录实际焦点并验证真实 Tab 离开/Shift+Tab 返回。③移动端按设计在 ≤760px 隐藏 `.sidebar-bottom`，移动侧栏与顶栏退出按钮可见，脚本按视口检查对应元素。
- **键盘范围：** 每视口 `focusAudits` 16 条，仅 **6 条为真实 Tab/Shift+Tab 记录**（4 `real-tab-traversal` + 2 `real-shift-tab-return`），仅用于证据定位 summary/列表。9 条为 Tab 后程序聚焦，1 条为直接审计（`activeFocusVisibleCount=15`）。
- **只读与纠错流程：** 仅 1 次隔离 bootstrap 登录 POST 和隔离数据只读 GET（10 次 API 请求）及归并记录按需 GET。管理员纠错面板初始折叠且展开前无请求，展开后单次限定范围 GET。拆分/合并只选有效选项、填测试原因并**到达二次确认后取消**，未确认提交。未提交纠错、复核、生成或导出，未触发实例化或外部请求。无 HTTP/控制台/页面错误，无横向溢出（仅预期登录 POST）。
- **证据与遮挡边界：** 证据首条核对书名、页码、前 140 字截断与说明。多定位默认闭合，数量只在 summary 出现一次，Enter 展开条数/页码与 API 一致。“查看引用原文页”和完整来源切换仅核对存在、初始折叠、不自动加载，**未点击完整分块或页图像**，未触发 `POST /documents/{id}/chunks/lookup`。**截图不可共享：** 报告已递归脱敏凭据，不含令牌/请求头/Cookie/原文全文/关系事实文本，截图仍显示业务界面内容（标题、关系文本、摘录预览等），仅视口范围并遮罩临时账号、登录字段和侧栏身份区。
- **边界：** 只覆盖 `1ef441c` 图谱页只读流程，不覆盖之后提交或改动、完整 8 页登录工作流、五类角色入口/服务端一致性、读屏/辅助技术、对比度、200% 缩放或真实手机，非正式环境、人工准确率或线上写操作验收。界面约定与未覆盖清单见 [业务工作台界面设计指引](business_ui.md)。

## 5. 真实 PDF 文本层、视觉 OCR 与多格式结构

### 5.1 10 本 PDF 初次文本层测量

`output/verification/pdf-corpus-1221.json`（2026-12-21，`failed_books=0`）：解析器 `business_core.parsers.PyMuPdfPageParser`，版本 `pymupdf-structure-v3`，策略 `recursive-boundaries-v2`，最小/最大 0/4000 字符，重叠 400。“待视觉页”指 `image_status` 为 `unresolved`/`failed`，不等于无文本或 OCR 完成。locator/哈希异常 0 仅说明结构定位与哈希自洽，不代表语义正确。

| 书序号 | SHA-256 前缀（12 位） | 物理页 | 已解析页 | 结构块 | 文本切片 | 待视觉页 | locator/哈希异常 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `b2cef01f9640` | 170 | 170 | 3559 | 42 | 9 | 0 |
| 2 | `ba5e605cc8c6` | 300 | 300 | 6470 | 49 | 1 | 0 |
| 3 | `745b309c43b1` | 468 | 468 | 9850 | 75 | 1 | 0 |
| 4 | `2a5e7b6bf137` | 352 | 352 | 0 | 0 | 352 | 0 |
| 5 | `82e05ac0b98a` | 61 | 61 | 659 | 22 | 61 | 0 |
| 6 | `e78dfc6aaff8` | 272 | 272 | 0 | 0 | 272 | 0 |
| 7 | `e4479bc81cda` | 156 | 156 | 0 | 0 | 156 | 0 |
| 8 | `0f7b23f160d2` | 437 | 437 | 0 | 0 | 437 | 0 |
| 9 | `d7240471721c` | 289 | 289 | 0 | 0 | 289 | 0 |
| 10 | `41c014ecabea` | 290 | 290 | 1 | 1 | 289 | 0 |
| **合计** | — | **2795** | **2795** | **20539** | **189** | **1867** | **0** |

10 本均 `structure_complete=true`、无缺失页。书 4/6/7/8/9 初次无结构块/切片，书 10 仅 1 块/1 切片。**2795 页与 1867 待视觉页仅为初次文本层测量，未全量 OCR/视觉增强或入图。** 书 5 有 22 切片但 61 页均待视觉，说明两者可同时存在。历史曾对 170 页书旧版 27 切片入图，对 437 页扫描书完成 437/437 视觉识别和 140 切片入图；不能扩展为本次 10 本语料的 OCR/入图/事实准确性验收。

### 5.2 两个图像型页面的真实模型视觉复看

`output/verification/vision-1221.json` 记录书 9 第 285 页书目页、书 6 第 8 页目录页（均 0 提取字符、含嵌入图像，现有 PNG 与容器重渲染哈希一致，页面哈希匹配文档记录）。

- **目录页：** 既有记录与容器复跑均 25/25 标题和页码匹配，无缺项/多项/拒答，差异仅点线引导长度和标题空格。既有记录无模型字段，视觉模型路径由经业务 `PageEnricher` 的容器复跑确认，未从旧文件推断。
- **书目页：** 既有记录 26 条完整、0 缺失/0 多余，容器复跑也 26/26 完整、页码存在、无拒答。既有记录有 1 处姓氏漏尾字母、1 处音译词漏字母、4 处过度纠正、3 处声调归一、4 处标点变化、1 处引号/冒号空格/引导线归一；复跑仍有姓氏尾字母、多字符、国籍形容词、句点和引导线差异。**OCR/视觉输出有词级与标点归一差异，不能当作逐字原文。**
- **局限：** 仅复核两个图像页，未覆盖 10 本全量 OCR/视觉增强，未人工逐条批准，不得据此宣称全书文本准确率、视觉质量验收或关系事实正确。记录只含统计、哈希和差异类型，不含原文。

### 5.3 非 PDF 多格式结构与来源定位

`output/verification/format-locators-1221.json` 核验 9 份文件：TXT 1、Markdown 4、HTML 2、DOCX 1、DOC 1。DOC/DOCX 由容器镜像内公开 Python IDLE 文档 `help.html` 在本机 LibreOffice、隔离 HOME 下转换，**不是用户真实原始 DOC/DOCX**，且不含表格行，不能评价真实 Word 版面保真。

- **契约与版本：** `plain-text-structure-v1`（TXT）、`markdown-structure-v4`（Markdown）、`html-structure-v3`（HTML）、`docx-structure-v1`（DOCX）、`antiword-utf8-structure-v1`（DOC）。Markdown v1→v2 避免把旧 `document_relative` 偏移静默重解释为 `block_local`；v2→v3 仅改变表格提取语义（不规则行列对齐、行内代码管道），v3→v4 仅改变提取语义（frontmatter 元数据块、引用式链接、脚注、内嵌 HTML），偏移仍为 `block_local`，已存储的 v2/v3 清单/来源块快照保留原版本且不被重写。HTML v2→v3 仅改变提取语义（块边界、无 alt 图片空格占位、链接 `label (href)` 与 colspan 标注、嵌套表独立 `table_index` 归属、忽略 title 与隐藏内容），偏移仍为 `block_local`，已存储的 HTML v2 快照保留原版本且不被重写。TXT/旧 DOC 用 `document_relative`（`decoded_source[char_start:char_end] == block.text`），HTML/DOCX/Markdown v2 及以后用 `block_local`（`char_start==0`、`char_end==len(block.text)`）。标题上下文 locator 单独校验，不要求逐字进入 chunk 正文。
- **结果：** 9 份全部重解析成功。修复前 Markdown `chunk_locator_relative_bounds_invalid=490` 降为 **0**，正文片段缺失 `recovered_fragment_not_in_chunk_text=50`（混入按设计不逐字进入正文的标题上下文）降为 **0**。274 个标题上下文 locator 不逐字出现在 chunk 文本属预期契约。汇总 9 文件、2036 块、194 chunk、275407 chunk 字符、输入 364820 字节。确定性重解析均 true，chunk 文本 SHA-256 均有效、最大长度符合限制，非空白字符覆盖完整（`all_non_whitespace_block_text_characters_covered=true`）。
- **边界：** `all_non_boilerplate_block_text_fully_covered=false`，9 文件均有块边界空白裁剪间隙（覆盖率约 0.90–0.994），不是非空白字符遗漏，不能称为逐字符全文覆盖。复杂 PDF/HTML/Word 版面、图像、页眉页脚、脚注、表格和真实用户原件仍待验收。

### 5.4 两种分块边界策略的离线结构对比（10 本 PDF）

`output/verification/chunk-profiles-1221.json` 与 `output/verification/chunk-profile-boundaries-1221.json`（2026-12-21，均 `comparison_type=structural_only`）在同一批 10 本本地 PDF 页/来源块快照上比较 `recursive-boundaries-v2`（换行优先：段落 → 换行 → 句末）与 `recursive-sentence-first-v1`（句末优先：段落 → 句末 → 换行）。不调用 OCR/LLM/网络/数据库，不保存或输出原文。

| 参数集（最小/最大/重叠） | 两策略各 chunk 数 | 相同 chunk | 各自特有 chunk | 句末标点边界（换行优先 / 句末优先） |
|---|---:|---:|---:|---:|
| 默认 `800/4000/400` | 189 / 189 | 163 | 各 26（合计 52 不同） | 54/129 / 54/129 |
| 低界探针 `200/1200/120` | 555 / 555 | 493 | 各 62（合计 124 不同） | 151/495 / 165/495 |

- **语料与校验：** 10 本、2795 页、20539 个来源块（19320 有效来源块），两档均无失败文档，3 本分块多重集不同、7 本相同。5 份无可提取文本 PDF（书 4/6/7/8/9，共 1506 页）两策略均 0 chunk，**1867 待视觉页**仍未 OCR/视觉增强。两档 × 两策略的非空白字符漏失、locator/摘要/页码/序列异常、重复 chunk 文本哈希、超长块和重叠越界均 0。低于最小值的短块默认 16/16、低界 7/7，属长度统计而非漏失（`nonwhitespace_coverage_complete=true`）。
- **句末标点统计范围：** 只统计同文档相邻、`section_path` 相同、均非表格行的分块对（文档末块、跨章节、表格块不计分母）。左块去尾空白并反复去尾右引号/括号后，末字符属 `。！？；!?;.` 才计。默认两策略均 54/129，低界 151/495 对 165/495。只描述结构边界字符，不衡量语义完整性、证据支持、关系抽取或分块质量，**不能推断任一策略更优**。

表内统计及旧报告数据只代表当时工作区脚本与未入库补充脚本输出，不是当前 CLI 产物，也不由当前脚本复现。当前 CLI 独立结果另记如下，不回填旧表。

- **旧报告与脚本边界：** 旧报告 `chunk-profile-boundaries-1221.json` 的 `source_files_sha256` 记录比较脚本 SHA-256 `0ef5b4b0ee258059eb387a7a8c50b6fed1a38156852107789120c69011ac5f1e`，以及 `business_core/documents.py` `2883a640c7bffe397d04b080fc47791cec952d9f6ecfeccb49102ce11e6bf1cf`、`business_core/parsers.py` `411a3454aeeb0a229f614ecc0aa283d60da086858d3607f11ece5248924b9247`。旧报告标点与多重集统计来自当时未入库补充脚本，不是当前 CLI 产物。
- **`41f0930` 脚本与原始 stdout 前缀：** `scripts/compare_chunk_profiles.py` SHA-256 `70001b686e89c7caea77d3fc4c7aa3be0168c07376118e11aa2a709ff530c2a4`。`output/verification/chunk-cli-{default,short}-1221.json` 原始 stdout 前置 156 字节 MuPDF 错误（3 次 `MuPDF error: format error: No default Layer config`），整文件严格 JSON 解析失败。剥离后余 74076/74082 字节，与对应 `chunk-cli-fixed-*.json` 逐字节相同，策略统计不变。
- **`9f1bfd6` 当前脚本与两档固定结果：** 脚本 SHA-256 `cbbe4c67f8f5478ca0f38544387781cb3c6eb28f4d895c0e47a94e239551938b`，隔离 MuPDF/解析器 stdout 与 stderr 后，`chunk-cli-fixed-default-1221.json`（800/4000/400）与 `chunk-cli-fixed-short-1221.json`（200/1200/120）均整字节严格 JSON 成功、无前后缀。均为 10 文档、2795 页、19320 有效来源块、0 失败，chunk 189/189 与 555/555，差异 52/124，标点边界同旧表，异常和非空白漏失 0。只描述结构边界，不评价语义/事实或策略优劣，未 OCR/入图。
- **错误契约与复现命令：** 当前脚本含 `boundary_punctuation`（定义同上）。不存在/空/无 PDF 目录脱敏非零退出（`main` 返回 2 且无 stdout），解析失败文档计入失败并返回 1。命令与固定结果参数一致（`app-dev` 容器仓库根、隔离只读语料路径，仅输出脱敏结构 JSON）：

```sh
/opt/venv/bin/python -m scripts.compare_chunk_profiles /workspace/spec/舰队战术合集 \
  --min-characters 800 --max-characters 4000 --overlap-characters 400
/opt/venv/bin/python -m scripts.compare_chunk_profiles /workspace/spec/舰队战术合集 \
  --min-characters 200 --max-characters 1200 --overlap-characters 120
```

### 5.5 文档分块 API、隔离副本与只读浏览器核验（`a114c25`）

- **隔离 API（`output/verification/chunk-api-final-1221.json`，passed，270/270，代码头 `a114c2596de6b60762e882b618655ff9ba2a0068`）：** 隔离两页真实 PDF 上完成 3 份登记、5 次预览/5 次采用、4 次页图像/4 次 chunk lookup。采用后保留策略/参数/来源且 `ingest_status=not_started`，预览不写入。详情与采用/最终读取响应不回 `ingest_lease_token`/`storage_key` 等内部字段。陈旧预览/跨策略摘要 409、未知策略 422、缺失分块 lookup 404 均覆盖。仅隔离小样本，不代表全量/写入/入图或 OCR 验收。
- **隔离副本损坏/错绑（`output/verification/chunk-corruption-final-1221.json`，passed，32/32）：** 仅篡改隔离存储副本（原输入 PDF 未变、注册哈希/路径隔离）或制造副本错绑时，相关详情/页图/批量 lookup 返回 409，不写载荷、不返回原文，详情不回内部字段。正常临时 PDF/TXT 上传/详情 201/200。只验证隔离副本，不是正式存储破坏性验收。
- **只读浏览器（`output/playwright/chunk-profiles-final-1221/report-{desktop,mobile}.json`，各 passed，69/69）：** 1440×900、390×844 及 760/800/960 宽度控件均在内容区/视口内，无页面级或抽屉/面板横向溢出。超宽表仅在 OpenUI `.openui-table-container` 内层滚动（390 时内容 835/容器 357/`maxScrollLeft=478`，外层 359/359）。仅 1 次隔离登录 POST、3 次只读预览 POST（含额外异常参数预览）与只读 GET，无采用/入图/写请求，未发 chunk lookup，无外部/HTTP/控制台/页面错误。真实键盘覆盖控件顺序/可见焦点/Enter 预览，未点击采用。参数 253/256/0 产生 6 条低于最小异常并验证筛选/恢复完整列表。两种已存策略摘要与参数预览匹配。仅到预览，不代表采用/入图/导出或全流程通过；额外超长文件名行操作遮挡不在该通过范围，相关首轮记录与后续 CSS 修复见 5.7；脱敏截图仍含界面内容，不可共享。
- **失败与修复：** `41f0930` `TabsTrigger` 缺 `text` 导致页签无标签，`chunk-profiles-1221` 两视口脚本在 `target_strategy_selected` 超时失败。`77f1772` 改用 `text` 并导出详情视图修复标签，但 `chunk-profiles-fixed-1221/report-mobile.json` 仍 53/54，仅 `chunk_controls_within_viewport` 失败（savedDefault 4、previewDefault 5 控件越出视口，移动 837/362 裁切，桌面 54/54）。`89e6b08` 约束详情布局后，`a114c25` 两视口各 69/69。

### 5.6 图谱邻域组件的离线回放（`41f0930`→`77f1772` 重叠修复与 `d71ecd5` 选中行/缩放）

两份报告均为真实 `GraphNeighborhood` 组件/CSS 离线打包与 `page.setContent` 回放，无服务/API/数据库/网络调用。`output/playwright/graph-layout-1221/{before,after}/layout-replay.json` 用 12 实体、10 关系、1 共享实体拓扑（关系名/谓词/来源元数据保留，标签同长度脱敏），修后含 `1811c81` 去重叠修复；每视口 12 个独立新上下文，失败不筛选/重试。

- **修前（`41f0930`）：** 桌面 1440×900 3/12（9 轮重叠、最多 2 对相交、0 越界）；移动 390×844 2/12（9 轮重叠、最多 2 对、6 轮越界）。失败项含 `initial_no_node_intersections`、`initial_all_nodes_within_canvas`（移动）与 `reset_geometry_ok`（桌面 9/移动 10 轮）。
- **修后（`77f1772`）：** 双视口各 12/12、17 项全真，重叠/越界/重置后相交均 0；移动初始 zoom/`minZoom` 约 0.210–0.261，12px 标签有效约 2.53–3.13px。消除重叠不等于可读性或验收通过，**不含 `d71ecd5` 选中行/缩放控件，也不是全应用验收**。
- **`d71ecd5` 选中关系行与有界缩放（`output/playwright/graph-readable-1221/after/layout-replay.json`）：** 快照 `d71ecd56eba0df3e29fe6187cb5765c03b7f6c2a`，同一拓扑（关系/来源元数据与证据范围保留，节点标签按原长度等长中文匿名替换），在 `--network none` Playwright 容器运行。双视口各 12 个独立新上下文，各 12/12、24 项检查全真、`failed_checks=[]`；初始/适应画布/重置每轮各核对 66 对节点标签（12 选 2），无交叠/越界；全状态无页面级横向滚动，页面/控制台/请求错误 0。
- **可读性与键盘：** 初始标签节点 12px、边 10px；桌面 zoom 0.437–0.774；移动 zoom 0.204–0.272（节点标签有效约 2.45–3.26px，边约 2.04–2.72px），仍是需选中关系行再放大的缩略图。选中后画布下方显示 14px 可换行“源实体 → 关系名 → 目标实体”行（与 fixture 哈希一致、无裁切/溢出、距画布 6px）。缩放按钮带中文 `aria-label`/`title`，聚焦并等 OpenUI 描边过渡稳定显示 2px 实线（约 175–190ms），移动按钮 36px 且在视口内。键盘从程序聚焦“缩小关联视图”起，经真实 Tab/Shift+Tab/Tab 到“放大关联视图”、Enter 放大到 1.2（桌面由 0.949、移动由 0.567），渲染节点字号 ≥14.4px、边 ≥12px，焦点实体居中偏移 0。缩小（1.2→0.95）、适应画布与重置保留图实例/拓扑/坐标，重置清除焦点/淡化并保留选中边，几何、居中与可读性检查均满足。
- **首次失败与复跑（`attempt-1-failed/`、`correction-basis.json`）：** 首次仅 `zoom_controls_keyboard_focus_and_activation` 失败，其余全真。根因是 OpenUI `IconButton` 的 `transition: all 0.12s ease` 与 2px 焦点描边在过渡起点立即测量：1ms 时 `focus_visible=true` 但描边 0px，Enter 后等待测得 2px 实线。修正仅在新临时副本每次焦点变化后等描边稳定（3 个稳定动画帧、上限 900ms）并记录采样，未改可见性、阈值、检查项、视口、fixture 或产品；完整复跑通过，失败目录与依据保留。
- **边界：** 离线几何/交互回放（`business_acceptance=false`、`end_to_end_numeric_conclusion=false`），不是完整页面或业务走通。不覆盖 API/认证/数据库/检索/入图、会话恢复浏览器流程、整仓新版验收或超长文件名遮挡行操作；不把默认缩略图写成可读（移动约 2.45–3.26px），也不据此写业务通过。关系证据无 `source_title`，面板标题可能回退 UUID；COSE 随机布局每轮独立统计、失败不筛选/重试，标签等长匿名替代，容器字体度量可能略有差异；脱敏截图仍含界面内容，不可共享。结果仅对应 `d71ecd5` 快照与该匿名 fixture。

### 5.7 任务隔离与文档列表

- **当前复验（固定 `b2579988793cb9f7529440e45003da2dde6aaa98`，`output/playwright/job-session-1221/` 九份脱敏 JSON 报告）：** 报告为 `api-report.json`、`report-desktop.json`、`report-mobile.json`、`width-320/report-mobile.json`、`width-760/report-mobile.json`、`lifecycle-cancel-report.json`、`lifecycle-reingest-report.json`、`recovery-desktop.json`、`recovery-mobile.json`。输入为隔离两页真实 PDF（87 字符无空格长名、21 字符普通名，哈希前后未变，结构完整且无待视觉页）；管理员在两个不同范围各登记 1 份文档并各入队 1 个 queued `document_ingest`（共 2 文档、2 任务），两位受限用户各仅见本范围 1 份文档与 1 个任务，跨范围任务 404/隐藏、文档 403、语料列表拒绝；上传 201、入图 202 queued，公开响应不含 `storage_key`/`ingest_lease_token`，新任务事件仅 `enqueued`/`queued`，无 worker 且任务仍 queued。
  - **隔离 API（`api-report.json` 60/60）：** 覆盖双范围登记、入队、隔离与初始排队；实测仅两文档两范围，不代表大量任务或全量数据。
  - **文档列表四宽度（`report-desktop.json`、`report-mobile.json`、`width-320/report-mobile.json`、`width-760/report-mobile.json` 各 81/81）：** 1440×900、390×844、320×844、760×844 下首列宽分别为 360/240/220/240px，长名标题区域 312/196/173.6/196px，87 字符长名分别 3/4/4/4 行、普通名均 1 行；表格内层最大横滚 0/511/561/147px，页面横向溢出均为 0，长名与普通名均可完整查看和触达行操作。两个受限用户在独立无 `opener` 页签登录并刷新后只见各自授权 1 项；管理员见 2 文档与 2 任务，名称/排队标签不重复，活动 queued 行无入图按钮，两文档详情真实打开并关闭（GET 200）；每视口 3 次登录 POST、其余为 GET，无外部/HTTP/控制台/页面/失败请求错误，旧浏览器任务存储 16 次观测均不存在，浏览器未触发写入。截图含业务界面内容，不可共享。
  - **取消、恢复与重提：** `lifecycle-cancel-report.json` 19/19：仅取消长名任务，文档转 failed、任务转 cancelled，普通任务仍 queued，无 worker 处理。`recovery-desktop.json`、`recovery-mobile.json` 各 27/27：1440 与 390 视口登录及刷新后仅已取消文档出现可用重提按钮，活动 queued 文档无入图按钮，两行详情均真实打开（每视口 4 次详情 GET 200），仅登录 POST 与 GET、未点击重提且无写入。`lifecycle-reingest-report.json` 23/23：重提返回 202 并创建新任务 ID，重复取消旧任务返回 200 且旧任务保持 cancelled，新任务与普通任务均 queued，最终共 3 个任务（1 cancelled、2 queued）、0 个 worker 处理，新入队任务事件仅 `enqueued`/`queued`；取消与重提只在隔离数据 API 执行。
  - **前端与测试边界：** `b257998` 前端 216/216 通过且构建成功；`19a9c63` 仅加强未识别页入图确认的取消提前返回测试，不改变运行行为。恢复/保留超过 100 条任务的行为只有前端单测，浏览器实测仅两文档两范围。
- **历史对照：** `876375c` 首轮 API 60/60、双视口各 76/76，但 76 项漏检 390px 首列 56px、可用文字 11px 不可读；`ecc8737` 增加最小列宽 `clamp(220px, 68vw, 240px)` 与 320/390/760px 断言，前端 199 项通过且构建成功。`65e12f0` 二轮 API 60/60、桌面 81/81、手机 79/81（2 项失败：普通文件名完整但未达预定 145px 等），未进入取消重提阶段；前端 210 项通过且构建成功。`7e63c2e` 七份报告首次全部通过（API 60/60、双视口各 81/81、取消 19/19、恢复双视口各 27/27、重提 23/23），`5ebf1fa` 修正待识别页入图提示文案（输入无待识别页，未走该确认），容器完整前端 211 项通过且构建成功。
- **边界：** 浏览器仅真实 UI 登录 POST 与只读 GET，无写操作，未启动 worker/模型；隔离数据准备、用户/文档登记、入队、取消与重提均由隔离 API 写入。不代表实际摄取完成、生产恢复、真实设备、读屏或完整业务验收；仍缺点击重提、采用/入图/导出等真实用户完整写操作与抽屉宽度单独验收（文档列表四宽度已实测，不等于抽屉宽度；5.5 仅覆盖既有 1440/390/760/800/960 视口面板，不含 320 抽屉宽度）。以上结果仅对应各自固定快照，不覆盖正式环境、五类角色完整入口或 8 页工作流；整仓门禁仍仅对应 `876375c`（第 2 节）。

### 5.8 PDF 页图区域裁剪契约与验收边界

- **接口契约：** `GET /api/v1/documents/{document_id}/pages/{page_number}/image` 新增可选查询参数 `region=left,top,right,bottom`。四个值为归一化显示坐标，均在 `[0,1]`，原点在页面左上角，按包含页面旋转的显示矩形与裁剪框换算；省略 `region` 时完全保持原有整页 PNG 行为。响应仍为 `image/png` 且 `Cache-Control: private, no-store`，并继续先执行语料/图谱范围、文档身份、PDF 格式、页码与原件摘要校验；区域渲染不写入页面、文档或任务元数据，也不生成或持久化证据框。
- **严格校验与固定错误：** 缺项、多于或少于四项、非数字、`nan`/`inf`、空宽或空高、左右/上下反向及越界均返回 422，`detail` 固定为 `region must be left,top,right,bottom as finite normalized numbers in [0,1] with left < right and top < bottom`。渲染前按显示矩形和 1.5 倍渲染比例估算像素上界（每轴向上取整并加 1 以覆盖 MuPDF 的像素取整），超过共享预算 `MAX_PAGE_RENDER_PIXELS = 8_000_000`（`MAX_PAGE_REGION_PIXELS` 保留为同一值的别名）返回 422 固定 `region is too large to render safely`，不会先分配整页 pixmap 再裁剪。整页渲染使用同一预算：显示矩形乘渲染比例后的估算像素超过上限时返回 422 固定 `page is too large to render safely`，不会分配超大 pixmap。缺页 404、摘要不符 409、越权 403、其余渲染失败 502 与整页路径一致。
- **解析与增强状态：** 文档解析时整页渲染被像素预算拒绝的页面仍按页序保留，但不会把空图交给 enricher，也不会标记 OCR 成功：无可提取文本时 `ocr_status` 记为 `failed`（而非 `pending`），有可提取文本时保持 `not_required`；存在视觉内容或视觉状态未知时 `image_status` 记为 `failed`（而非 `unresolved`），无视觉内容时为 `not_applicable`。同步页增强返回 422 固定 `page is too large to render safely` 并把该页失败状态持久化；后台页增强把该页记为失败并由任务报告失败页。上述失败状态会阻止在未处理的情况下开始图谱摄取。
- **自动化证据：** 解析器回归验证四色象限区域、90/180/270 度旋转、裁剪框偏移、非法输入、像素上限、页码/加密和整页渲染不变。路由回归覆盖 PNG 与私有缓存头、区域图与整页图不同、旋转页、裁剪页、非法矩形、越权、缺页、摘要不符且不回显摘要/存储键，并验证区域请求前后文档元数据不变。前端在 PDF 来源视图增加区域输入、应用/重置和陈旧响应守卫。
- **验收边界：** 以上为合成 PDF 的解析器、路由和前端行为测试，不是真实语料、区域级 OCR 或来源引用验收，不产生证据框，也不改变 OCR、抽取提示、图谱或媒体编辑。未进行真实浏览器交互核验；整页与区域渲染现在共用 8M 像素预算，超过预算的页面会被明确拒绝或标记失败，而不是静默渲染。

### 5.9 页面视觉描述区域来源契约（TODO 3.4 部分）

- **数据契约：** `PageContent` 新增 `visual_descriptions`（同页最多 32 条 `PageVisualDescription`）、`enrichment_model_version` 与 `image_source_sha256`。每条已接受描述包含 `kind`（`image`/`chart`/`caption`）、非空描述文本、`region`（`left/top/right/bottom` 均为 `[0,1]` 有限数字且 `left < right`、`top < bottom`）、`model_id`、`model_version`、逐条 `confidence`（`[0,1]` 且拒绝 bool/NaN/无穷）与 `source_sha256`（64 位小写十六进制）。旧 `PageContent` 默认序列化省略三个新字段，旧记录不重填；旧版仅返回 `image_description` 的模型响应兼容生成一条 `kind=image` 的整页 `[0,0,1,1]` 区域记录。聚合 `image_description` 仍进入来源块/分块文本。
- **模型响应与拒绝：** 视觉提示词要求返回 `ocr_text`、顶层 `confidence` 与 `visual_descriptions` 列表；结构化项经严格类型/边界/文本长度/置信度校验，任一项非法或超过条数上限时整次响应拒绝（该页按失败处理，不持久化部分接受记录）。模型 ID/版本固定记录为配置模型与提示/契约版本 `page-vision-regions-v1`；`source_sha256` 为送入模型的整页渲染 PNG 字节 SHA-256。
- **同步/队列写入：** 同步单页增强与后台批量增强在持久化前校验结果文档/页码、配置模型 ID、每条描述的模型 ID，以及结果/描述的来源哈希与本次渲染 PNG 摘要一致；不匹配按页失败处理，不保存已接受描述。
- **范围/可见性过滤：** `GET /api/v1/visual-descriptions` 支持 `corpus_id`、`group_id`、`document_id`、`page_number`、`kind`、`limit`、`offset` 筛选，重用文档语料/图谱范围权限（显式越权筛选返回 403，受限账号未授权范围记录不返回），SQL 先按存储载荷中的范围字段过滤再只投影匹配的已接受描述，并跳过无效载荷；无会话返回 401。文档详情中的页面记录沿用既有语料/图谱范围与身份校验。
- **自动化证据：** `tests/business_core/test_page_visual_descriptions.py` 覆盖坐标/置信度/哈希/条数边界、旧记录序列化兼容与页面/描述模型/版本/来源哈希一致性；`server/tests/test_business_visual_descriptions.py` 使用合成 PDF 与内存假模型响应/假传递函数覆盖结构化接受、旧响应整页回填、非法响应拒绝、同步与批量持久化、渲染 PNG 与来源哈希一致性、哈希/模型不匹配拒绝、`DocumentStore` 范围筛选/无效记录跳过及 `GET /api/v1/visual-descriptions` 权限/筛选/参数校验。全部回归不调用真实模型或网络服务。
- **验收边界：** 这是合成假模型与合成 PDF 的服务/API 契约验证，不是真实视觉模型区域定位质量、区域裁剪后的视觉理解、全书图表语料或人工视觉验收。当前仍向模型发送整页 PNG，区域坐标由模型自报并按边界校验，未按区域单独裁剪送模或逐区域比对图像内容；文档详情前端仍只展示聚合 `image_description`，旧记录不回填新字段。

**导出边界回归（TODO 8.12，`5a5459e0`）**

- **合成夹具与容器验证：** `server/tests/test_business_export_boundaries.py`（23 项）覆盖空 approved 选择（预览 0/正式导出 422 无归档）、draft/needs_review/rejected 不进入导出、仅 approved 计入 `MAX_EXPORT_SAMPLES` 精确/超限批次（超限 413）、产物字节按 UTF-8 而非字符计数、六种格式中文/emoji 原文往返且 JSONL/ZIP 未转义、ShareGPT 单轮 human/gpt 与多轮/额外字段拒绝、六种格式 `include_think` 开/关、空/无定位/空白 source_id 证据及空白 provenance/生成阶段 provenance 在预检报告无效且正式导出 422。共享 `validate_sample` 现在在序列化前拒绝空白证据/来源字段和 provenance，避免落到最终产物校验 500；`tests/business_core/test_datasets.py` 增加对应 adapter/空 JSONL 读取回归。定向容器运行：新模块 23 passed，导出四模块合计 145 passed，`tests/business_core/test_datasets.py` 308 passed；同代码 `5a5459e0` 全量容器（`--network none`、无 Neo4j/FalkorDB/Neptune）server `tests -m "not integration"` 1718 passed/1 skipped，`tests/business_core`（除 datasets）371 passed/1 skipped/4 deselected；根 Ruff/Pyright（配置范围及 `business_core/datasets.py` 定向）与新测试/变更文件 Ruff/Pyright 通过，traceability 校验通过。仅合成夹具，不代表正式训练规模、真实大批次或外部目标框架验收；第 2 节固定快照记录不覆盖该提交。

## 6. 实现核对（按代码与提交）

**检索评估与证据来源**

- **`21ef292` 多来源定位指标：** `business_core.graph_evaluation` 保留 `evidence_locators`/`entity_evidence_locators` 的 `hits`/`evaluated_items`/`hit_rate` 包含覆盖指标，新增 `evidence_locator_sources`/`entity_evidence_locator_sources`。同一身份规则与每 example 一对一最大匹配：`full_source_hits/rate` 要求覆盖金标每个来源文件 SHA-256，`exact_hits/rate` 还要求哈希/类型、page/block/char 与 `section_path`/`table_index`/`row_index` 严格相等；`multi_file_*` 为多文件子集，空分母 `null`，未指定维度不惩罚。只测定位与来源完整性，不证明语义/事实/证据蕴含或人工复核金标集；格式见 [Graph 金标格式](graph_gold_set_format.md)，当前仅合成/流程用例与三份 trace 流程校验，无语料级准确率结论。
- **`1ef441c`、`4070750`、`43ba907` 来源元数据与块校验：** `1ef441c` 的 `GraphEvidenceSource.jsx` 提供书名/页码/定位摘要、多定位 `<details>` 汇总及展开逐条定位（区间 0 起始右开）、默认 140 字符摘录，按需加载分块并校验文档/分块 ID 与 `text_sha256`，忽略陈旧响应，用于图谱、样本、文档块视图并兼顾窄屏/键盘焦点，已被双书与双视口覆盖。`4070750` 在 `frontend/src/graph-review-evidence.js` 校验完整分块响应（引用、ID 匹配、无重复/额外/缺失、非空文本与摘要、任意顺序复用、跨文档隔离，每批 ≤100、并发 ≤4），仅前端单测覆盖，未被第 3、4 节覆盖。`43ba907` 的 `ChunkPreviewSummary.jsx` 按码点长度与活动配置汇总片段统计、重叠、上下限外数量与异常，支持异常筛选且缺阈值不编造，未被第 2–4 节覆盖。

**入图归并、失效标记与存储身份校验**

- **`e0225a6`、`e497605` 入图合并与结束标记：** `e0225a6` 在 `require_entity_context` 严格模式只允许同 group、同方向（source→target）、同谓词且规范化事实相同的边合并，候选按 group 隔离，重复/矛盾索引严格整数校验，跨范围忽略，不再默认反向/异名折叠，`root-clean-1221` 与 `876375c` 快照通过。`e497605` 写入前记录最小 `business_graph_ended_edges`（v1，episode 元数据含边 UUID、可空 `invalid_at`/`expired_at`，多次结束取最早失效/最晚过期），只记非本 episode 创建/复用且确实结束的边，不把结束写成来源或佐证；恢复/重放校验范围与时间边界，重复标记、缺失边、仍活跃、超边界、非法时间戳、缺驱动/探针失败均拒绝并保持歧义，无标记保留旧契约。
- **`11a4c20`、`3b010d1` 存储身份与分块校验：** `11a4c20` 在详情、分块查询、页面图/单页增强与批量 worker 中校验文档身份、来源块、归属范围、非空文本及 `text_sha256`/`file_sha256`（缺失 410、不匹配 409，worker 读原件失败使任务失败，不泄漏原文/摘要、不改存储，页面图 `Cache-Control: private, no-store`）。`3b010d1` 让图谱检索/解析与已存样本/导出证据共用同一分块校验（文档身份/存在、图范围、入图完成、语料授权、`chunk_id` 唯一、归属、非空 UTF-8 文本、正文 SHA-256 与 `text_sha256` 一致，失败不返回原文/摘要），第 5.5 节隔离 lookup/详情核验不等同检索全路径实测。

**关系复核修订号联动**

- `PUT /api/v1/graph/relations/{edge_uuid}/review` 要求必填 `expected_correction_revision`（缺失、布尔、负数或字符串返回 422），路由与仓储保存事务内均核对当前端点修订号，旧修订即使证据摘要一致也返回 409；复核表、审计与复核历史持久化 `correction_revision`，拆分后还原回相同证据摘要时旧修订复核仍按当前修订判定过期，搜索/复核响应历史按当前修订计算 `stale`，生成与导出复核门禁同时核对修订号与证据指纹。旧库启动迁移为复核表补 `correction_revision` 列默认 0 且不推定历史修订（存在修订的旧复核按过期处理需重新复核），缺失修订号的旧审计记录按 0 兼容。回归见 `server/tests/test_business_graph_corrections.py`、`server/tests/test_business_graph_correction_api.py`、`server/tests/test_business_graph_review_history_scope.py`、`server/tests/test_business_generation_api.py` 与 `frontend/tests/graph-search-state.test.js`。本轮容器定向结果：12 个相关服务端测试文件 556 passed，根 `make lint` 与相关服务端文件 Ruff 通过，前端目标测试 21 passed 且 Vite 构建成功（全量前端套件存在与本改动无关的既有会话头断言失败，未作为通过依据）；仅自动化单测，不代表完整人工复核或浏览器验收。

**分块策略、离线比较与界面**

- **`dc42903`、`395a668` 分块策略：** `dc42903` 将边界配置改为显式版本联合，`recursive-boundaries-v2`（段落 → 换行 → 句末 → 子句 → 空白）保持兼容并新增 `recursive-sentence-first-v1`（段落 → 句末 → 换行 → 子句 → 空白），保留表格/章节隔离、长度/重叠上限与精确 locator，未知/legacy 不用于新生成。`395a668` 令 `POST /api/v1/documents`、分块预览/应用接收可选 `chunking_strategy_version`（显式 null/不支持 422，省略用当前策略，`unversioned-legacy` 归默认），预览摘要绑定当前与拟采用策略，应用事务内校验文档身份/来源块/摘要/未入图，OCR 页面重建保留策略并迁移 legacy。
- **`41f0930`、`9f1bfd6` 离线比较脚本：** `41f0930` 新增 `scripts/compare_chunk_profiles.py`，SHA-256 `70001b686e89c7caea77d3fc4c7aa3be0168c07376118e11aa2a709ff530c2a4`，含 `boundary_punctuation`、两档 CLI 及空/无 PDF 目录脱敏非零退出（`main` 返回 2），原始 stdout 含 156B MuPDF 前缀（5.4）。`9f1bfd6` 更新脚本 SHA-256 为 `cbbe4c67f8f5478ca0f38544387781cb3c6eb28f4d895c0e47a94e239551938b`，隔离解析器/库输出后两档均为完整字节严格 JSON，剥离旧前缀后逐字节相同。
- **`4848eca`、`77f1772`、`89e6b08` 分块界面与详情布局：** `4848eca` 在上传/详情接入换行/句末策略下拉（默认 `800/4000/400`，加载已存参数），`chunkProfileState.js` 校验表单与预览响应一致性，仅与当前参数/来源/配置快照匹配的预览可生成应用载荷，切换或刷新即失效，`a114c25` 只完成只读预览核验（5.5）。`77f1772` 导出 `DocumentDetailView` 并用 `text` 属性修复页签无标签，浏览器桌面 54/54、移动 53/54，仅移动控件越出视口失败。`89e6b08` 用 `min-width: 0`、单列 `minmax(0, 1fr)` 与换行约束限定详情布局，宽表仅在 `.openui-table-container` 内层滚动，双视口与 760/800/960 宽度均 69/69。

**图谱组件与驱动稳定性**

- **`0ba628f`、`d71ecd5` 驱动取消与图谱控件：** `0ba628f` 将 Neo4j 索引查询协程延到取得并发信号量后创建，避免取消遗留未等待协程/任务。`d71ecd5` 在选中关系时于画布下方显示“源实体 → 关系名 → 目标实体”（名称回退 source/target），提供带中文 `aria-label`/`title` 的缩放按钮，按 `minZoom`/`maxZoom` 围绕选中实体、关系中点或视口中心有界缩放（步长 0.25，<1 时至少到 1.2），保留适应/重置，窄屏按钮 36px；第 5.6 节离线回放覆盖选中行、缩放与键盘焦点。

**任务、生成与会话边界**

- **`761b20e` episode 声明元数据：** 元数据含 `author`/`source_url`/`authorization_note`/`usage_note` 任一时，`verified_episode_reference` 要求与登记文档精确一致，缺失字段仅登记为空时接受；非法/冲突拒绝、旧 episode 兼容且不回填。仅自动化 API/单测，`876375c` 快照通过，非旧数据迁移或旧图谱重跑。
- **`27a6d59` 取消入图跨租约对账：** 取消/重启在写锁内重读 job 类型/状态与 lease token，仅文档仍属该 job 或满足未认领释放条件时置失败，保留已完成、来源已变文档与后续重试；重复取消不覆盖后续失败原因，API/worker/重启统一对账。仅自动化单元/API，`876375c` 快照通过，非队列重放或故障恢复演练。
- **`cefcb5d` 零样本生成诊断：** `no_verified_graph_evidence`/`no_usable_questions`/`no_supported_samples` 失败保留目标覆盖与 `coverage_exhaustive=false`，任务 `FAILED` 且不持久化样本；候选单元隐藏事实标签，不返回事实/正文，`dataset_generation` 可 `succeeded` 返回 `result.status=failed`，取消优先。仅自动化单测，`876375c` 快照通过，非真实模型或浏览器流程验收。
- **`2887393`、`b257998` 授权会话恢复与近期任务保留：** 移除旧浏览器任务缓存；登录身份确认后读取授权任务列表最近 100 条及最近结果，当前登录期间新增任务不会挤出已知 `queued`/`running`/`retry_wait`，超窗终态清理，登出/切换账户以会话代次拒绝迟到响应；刷新不保证恢复接口窗口之外的任务或本地临时上下文。工作台仅展示最近 5 条，列表处理记录以实际加载的最新匹配任务为准。`b257998` 前端 216 项通过且构建成功；超过 100 条仅前端单测，浏览器实测仅两文档两范围；`19a9c63` 仅加强未识别页入图确认取消提前返回断言。任务隔离、无 `opener` 页签刷新、管理员任务列表及取消/重提核验见 5.7，不覆盖完整角色工作流。

**移动文档列表**

- **`876375c`、`ecc8737` 移动标题与列宽：** `876375c` 仅在移动文档列表取消首列 sticky、限制首列/标题宽度并允许换行，其他移动表格保留 sticky 首列，源码/CSS 断言通过但 5.7 显示 390px 下首列 56px、文字 11px，长名 78 行/1400px、普通名 13 行，不可读。`ecc8737` 为移动文档首列加 `min-width: clamp(220px, 68vw, 240px)`，标题 `width: min(220px, calc(68vw - 20px))` 并保持换行，补 320/390/760px 测试；前端 199 项通过且构建成功。
- **`5ebf1fa`、`7e63c2e`、`b257998` 提示文案、标题宽度与四宽度列表：** `5ebf1fa` 将未完成 OCR/图像识别的入图确认与 toast 改为准确说明待识别页中已提取文字也会写入图谱、尚未识别内容不纳入（前端单测覆盖；本次两页输入无待识别页，未走该确认路径）。`7e63c2e` 为移动文档标题容器加 `flex: 1 1 0` 以占满可用宽度，容器完整前端 211 项通过且构建成功。`b257998` 在 1440/390/320/760 四宽度文档列表各 81/81（首列 360/240/220/240px，长名区域 312/196/173.6/196px，长名 3/4/4/4 行、普通名均 1 行，表格内横滚 0/511/561/147px，页面无横溢），前端 216 项通过且构建成功；`19a9c63` 仅加强未识别页入图确认取消提前返回测试。取消/恢复/重提与只读边界见 5.7；文档列表四宽度已覆盖，不等于文档详情/分块抽屉宽度验收（5.5 仅覆盖既有 1440/390/760/800/960 视口面板，不含 320 抽屉宽度）。

## 7. 检索基线、旧 trace 与新 v2 结构 trace

以下三份历史 trace 保存在 `spec/` 中，均为**单查询、已知相关条目的排名覆盖与页范围包含检查**，不是语料级准确率，也不是 `recursive-boundaries-v2` 新入图后的验收。

| trace | 来源书（序号/截断哈希） | 已知条目与排名 | 已记录指标 | 边界 |
|---|---|---|---|---|
| [单书摘录 trace](graph_retrieval_evaluation_real_trace.json) | 书 5 `82e05ac0b98a`；摘录 `4dcfb1407a7e` | 1 查询、1 已知边，rank 2/8 | Recall@1=0、Recall@3=1、Recall@5=1、MRR=0.5；摘录 p1–2 覆盖金标 p1（1/1） | 只验证该已知条目排名与页范围包含 |
| [真实跨书 trace](graph_retrieval_cross_book_trace.json) | 书 2 `ba5e605cc8c6`（摘录 `a46b6c62df6b`）、书 5 `82e05ac0b98a`（摘录 `4dcfb1407a7e`） | 1 查询、2 已知边，rank 1 和 3/10 | Recall@1=0.5、Recall@3=1、Recall@5=1、MRR=1；位置覆盖 2/2；共享实体 UUID | 每条边仍只有 1 个来源 episode，不证明同一事实多书多来源聚合；来自 3 个摘录切片，不代表整书 |
| [真实完整书籍 trace](graph_retrieval_full_book_trace.json) | 书 1 `b2cef01f9640` | 1 查询、3 已知边，rank 1、3、8/10（旧版 27 切片入图） | Recall@1=1/3、Recall@3=2/3、Recall@5=2/3、Recall@10=1、MRR=1；覆盖 3/3 | 旧切片页范围 66–74、92–98、79–86（宽 7–9 页），只表示包含金标页；`recursive-boundaries-v2` 内存重解析为 42 切片（p72 落 71–76、p93 落 88–93、p163 表格带表头/行 locator），未写入图谱或重做检索评估 |

- **旧图谱范围复验：** 既有真实跨书图谱范围（历史数据）同查询只读浏览器复验返回 10 条关系 UUID（集合与旧 trace 一致），两条已知边仍在第 1、3 位，未验证来源计数 0，共享实体 UUID 一致，第 7–9 位次序略有差异。无人工审核，仍是单查询基线。更早 `graph-after-1221`（`59352b5`，桌面/移动各 82 项通过）早于归并记录、端点修订与排名纠错界面，不能代替第 4 节 `1ef441c` 132 项验证。
- **新 v2 结构 trace：** 最终隔离双书 20/20 运行（`cross-book-final-1221`）的结构事实固化为 [v2 跨书结构 trace](graph_retrieval_cross_book_v2_trace.json)，由 [test_cross_book_v2_trace.py](../tests/business_core/test_cross_book_v2_trace.py) 校验。`evaluation_type=offline_structural_evidence_baseline_without_gold_labels`，声明 `gold_labels_generated=false`、`accuracy_computed=false`、`semantic_support_claimed=false`、`observational_only=true`，旧 trace 仅 `reference_only=true`、`used_for_evaluation=false`。记录来源/摘录哈希、分块/episode 映射、重放前后计数/UUID 集合和两书独立单来源关系排名，**不是语义准确率、关系事实正确性或人工批准**。该运行数据为 3 分块/3 episode、25 实体/34 提及/34 关系，10/10 证据有效、无复核，与第 3 节 `1ef441c` 的 24 实体/33 提及/40 关系、33/33 不可混写。
- **旧运行与旧图波动诊断：**
  - `cross-book-final-1221`：20/20 通过，25 实体/34 提及/34 关系，两书各 5 条关系，共享实体两书独立单来源关系排第 1/2 位，仍两页摘录、无人工批准。
  - `cross-book-resolution-1221`（快照 `9a48b4b`/代码切片 `c0ebd17`）：29 项检查 **28/29**，resolution 9/9 通过（3 episode、24 实体/33 提及/39 关系，10 条关系 fleet 3/guide 7，10/10 证据有效、无复核）。唯一失败 `search_repeat_ranked_edge_uuids_deterministic`，重复查询同 10 条 UUID 但第 4/5 位互换（fleet 5→4、guide 保持 1），报告 `failed`，不得写成整体通过。快照早于端点修订/排名提交。
  - `query-ranking-1221`（`d07e598`，既有开发图 `cross-book-real-data-e2e`，39 条有嵌入边，31 次只读查询，`READ_ACCESS`）：同查询真实嵌入 6 次得 2 种 4096 维向量，仅第 5 次（索引 4）与基线不同（余弦 0.9998349554，最大分量差 0.005836345），使旧图 cosine top-10 第 4/5 位、RRF top-10 第 7/9 位互换（RRF 最大差 0.015873），全文排序不变；固定同一向量重复 4 次稳定。该诊断早于查询缓存且属另一旧图，不能证明新图谱第 4/5 位不稳定源于嵌入波动，也不证明新图稳定或通过，不含人工批准或金标结论。
  - 历史嵌入失败对照：首次新版双书 `cross-book-1221` 因真实嵌入服务批量 >8 返回重复循环索引失败（`ConnectionError` 只是次生错误），清理未留下可验收图谱。改按 8 项分批并校验索引/顺序/重复/维度后，真实 17 项 4096 维探针每项与自身余弦最高，最低余弦 0.9997639。

## 8. 全文索引开销与检索缓存边界

- **Neo4j 全文排序修复（`3150222`，`output/verification/neo4j-ties-fixed-1221.txt`）：** 修复前向 Neo4j 全文过程传 `{limit: $limit}` 使同分命中在 Cypher 过滤、`score DESC, uuid ASC` 排序和最终 `LIMIT` 前被索引预截断。修复仅在 Neo4j `get_nodes_query`/`get_relationships_query` 移除索引级 limit（其他 provider 保留原参数），在 Cypher 内过滤并排序后执行最终 `LIMIT`；edge/episode 直接用索引返回节点/关系及端点，保留 group/search/标签过滤，避免 LIMIT 后按 UUID MATCH。业务窗口仍为每方法候选 `2 × limit`。隔离验证覆盖 7 类查询（node/edge/episode/community × fulltext/cosine）在 `limit=4`、`limit=2` 各 3 次，满足同分 UUID 顺序、边界与过滤；查询形状/搜索套件、真实 Neo4j 集成测试与 150 个合成命中探测通过。该历史定向未运行全套 `make test`，与第 2 节整仓单次全量分开；其他 provider 未连真实数据库。
- **全文索引性能代价：** 修复后 Neo4j 全文过程产出全部符合 Lucene/group 条件的匹配索引文档，过滤、破并列和最终 `LIMIT` 在数据库内执行；选择性 Cypher 过滤下更多命中穿过数据库管线，延迟和内存随总匹配命中增长。结果不拉回 Python，全文字段仅在最终 LIMIT 后投影，edge/episode 去掉逐命中 UUID MATCH 扫描，这是以数据库侧处理换正确排序的已知代价。查询向量缓存（`7b65142`）只缓存校验后的向量（单进程 120 秒、最多 64 条，按 provider/模型/维度/图范围/授权语料摘要/规范化查询隔离，命中仍重验来源/复核/修订/范围，未命中/过期/淘汰重新嵌入并校验），不缓存检索结果或授权结论。第 3 节 6 次查询均在 TTL 内；缓存过期与 LRU 淘汰由 `server/tests/test_business_query_vectors.py` 单元回归覆盖，现场实测未触发过期/淘汰，也未验证重新嵌入。

## 9. 文档校验与未完成边界

- **人工复核与验收边界：** 三份旧 trace 的已知相关边和页码由人工选择，旧 437 页书发现的关系引用页错位和三条过宽归纳仅用于错误分类。视觉两页复看未逐条人工批准，第 3、4 节运行无人工复核/批准（`evidence_review_present_count=0`）。第 5.4–5.6 的离线结构比较、API/损坏副本校验、只读预览与组件回放，以及第 5.7 的隔离 API 排队/取消/重提与只读浏览器核验，也不构成人工事实审批。归并记录候选不等于确认，端点修订界面只到确认前取消。`876375c` 快照的自动化容器测试与 `761b20e`/`27a6d59`/`cefcb5d`/`2887393`/`876375c` 的单元/源码断言，以及 `5ebf1fa`/`7e63c2e`/`b257998` 的前端与构建检查（`19a9c63` 仅加强取消提前返回测试），同样不构成人工批准。没有全语料事实级人工验收或业务责任人批准。
- **未完成事项：** 1867 个待视觉页的全量 OCR/视觉处理，全量语料入图与新版切片更大规模复测，分块策略界面完整登录写入流程（采用、入图、导出），真实多格式用户原件验收，目标训练框架读取验证，性能/恢复/备份/高可用/生产恢复演练与正式环境验收，多轮对话生成和跨样本综合数据集质量评测。`876375c` 整仓容器检查只覆盖该固定快照的自动化测试与前端构建。`b257998` 的 `output/playwright/job-session-1221/` 九份报告记录 API 60/60、文档列表 1440/390/320/760 各 81/81、取消 19/19、恢复双视口各 27/27、重提 23/23，前端 216 项及构建通过；`19a9c63` 仅加强未识别页入图确认取消提前返回测试；浏览器仅登录 POST/GET、未启 worker/模型，取消/重提只在隔离数据 API，不代表实际摄取完成、生产恢复、真实设备/读屏或完整业务验收。仍缺真实用户完整写操作（含点击重提、采用/入图/导出等）与文档详情/分块抽屉宽度单独验收（文档列表四宽度已实测，不等于抽屉宽度；5.5 仅覆盖既有 1440/390/760/800/960 视口面板，不含 320 抽屉宽度）；整仓门禁仍仅对应 `876375c`，未对后续提交重跑。历史对照（`876375c` 76/76 漏检 11px、`65e12f0` 79/81 原失败、`7e63c2e` 七份报告全过）仅见第 5.7 节。`d71ecd5` 图谱控件仅见第 5.6 节离线组件回放，不是业务走通。上述事项不得用当前单页抽看、小规模双书运行、离线结构对比、隔离只读预览或组件回放替代。

## 10. 同一事实双文档 provenance 验收（可重复、真实 Neo4j、确定性模型替身）

- **测试与契约：** `server/tests/test_business_same_fact_provenance_acceptance.py`（`integration` 标记。仅在隔离开发容器中设置 `RUN_BUSINESS_SAME_FACT_ACCEPTANCE=1` 和一次性 Neo4j 的 `NEO4J_URI`/`NEO4J_USER`/`NEO4J_PASSWORD` 后运行；`DISABLE_NEO4J` 优先跳过）。两份中性的合成 Markdown 文档在同一图范围、各自独立语料：来源甲含共享事实和一条甲独有事实，来源乙含同一共享事实。文档经真实 `DocumentStore` 登记，逐分块走正常 `ingest_document_chunk`（与 worker 一样启用严格实体上下文），检索走正常业务 `_search_verified_relations`，图谱为真实 `ZepGraphiti`/Neo4j。LLM 与嵌入为确定性替身（按提示名路由、哈希词袋向量），无外部模型调用；运行使用唯一图范围、一次性容器网络与 tmpfs 数据目录，不发布端口、不使用持久卷。
- **本次容器实测：** 验收 `1 passed`。图中共享事实只有一条 `RELATES_TO` 边，`episodes` 依首见顺序为甲、乙两个 episode；甲独有事实一条边、一个 episode。全范围管理员检索返回两条关系，共享关系证据数为 2，每个证据的文档、分块、`source_locators`、摘录、`chunk_sha256` 与 episode 均与两份原始登记分块一致。仅授权甲语料的读者只返回甲独有事实，`unverified_source_count=1`，响应中不含乙的文档 ID、标题、分块 ID 或 episode ID。重放两份文档的全部分块均返回 `None`（已完成短路），边数、边 UUID、`episodes` 与检索证据指纹不变。
- **同容器回归：** 在该检出构建的 `Dockerfile.dev` 镜像内以 CI 相同环境（`LLM_API_KEY=ci-placeholder`、`DISABLE_FALKORDB=1 DISABLE_NEO4J=1 DISABLE_NEPTUNE=1`、telemetry 关闭）运行服务端默认套件 `tests -m "not integration"`：1695 passed、2 skipped（本文件按标记反选）。
- **显式多源表达与兼容：** `business_core.documents.SourceProvenance`/`RelationProvenance` 与 `GraphRelation.provenance` 表示同一事实的多个文档/页码/分块来源；`provenance.py` 的 `normalize_episode_ids` 兼容旧单字符串、逗号分隔和重复 episode 引用，`relation_provenance_from_references` 确定性去重并按文档/分块/页码/episode 排序，`verified_relation_source_references` 要求全部来源通过图范围、完成状态、分块完整性与语料可见性校验。`server/tests/test_business_provenance.py` 与 `server/tests/test_business_graph_api.py` 覆盖旧格式读取、多源规范化/排序/去重、确定性证据指纹及任一来源不可见时整条关系隐藏且不泄漏标识；仅结构/来源校验，不含模型调用，不代表语义准确率、人工复核或金标结论。
- **边界：** 这是两份合成文档、三个实体、两条事实和单个图范围的可重复结构/来源验收，使用真实图写入与检索，但不含人工复核/批准、金标、语义准确率、实体或来源冲突、缓存过期/淘汰、OCR/PDF、更大语料或端到端业务签字；不等于第 3 节的双书运行，也不代表总体检索质量或 Graphiti 事实抽取准确率。
