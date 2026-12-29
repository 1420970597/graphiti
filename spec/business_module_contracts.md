# 业务模块职责与模块契约

本文是业务模块边界与 `/api/v1/jobs` v1 接口的中文手册，对应 [需求规格](llm_training_data_preparation_requirements.md) 3.3、FR-12、FR-14、AC-15 及 [实施 TODO](business_implementation_todo.md) 1.16/1.17。阶段决策见 [阶段 0 决策记录](business_decisions.md) 0.2、0.3、0.11 与 [机器可校验记录](business_decision_records.json)（待签收），部署与验证口径见 [业务部署基线](business_deployment.md) 和 [文档与图谱验证记录](document_graph_validation.md)。本文不重复这些文档的细节或易过期统计。

**状态边界**：TODO 1.16/1.17 尚未完成。下文区分当前实现与今后规则。[模块契约回归](../server/tests/test_business_module_contracts.py) 只校验关键依赖方向和 `/api/v1/jobs` 的 v1 契约，不代表模块已完全隔离、私有表规则已强制，也不代表已完成正式部署或覆盖全部模块契约。

## 1. 模块与运行时

运行时入口为 [business_app.py](../server/graph_service/business_app.py)（FastAPI 模块化单体 API）和 [worker.py](../server/graph_service/business/worker.py)（队列 worker）。参考服务 `server/graph_service/main.py`、`routers/`、`dto/` 与 `mcp_server/` 不属于业务运行时和部署拓扑。

- **身份与权限**：[auth.py](../server/graph_service/business/auth.py)、`auth_router.py`、`identity.py` 管理用户、角色、语料/图谱范围、可撤销 bearer 会话和登录限流。`get_business_principal` 按请求读取角色范围，各路由调用 `require_roles`、`require_corpus_scope`、`require_graph_scope`，无中央授权模块。`audit_repository` 复用时共用仓储连接写审计。队列任务在持久载荷中另存稳定账号 ID，worker 领取后经 `job_authorization.py` 复用同一套角色与范围规则重新授权，见 4.3。
- **文档解析与存储**：[documents_router.py](../server/graph_service/business/documents_router.py)、[document_store.py](../server/graph_service/business/document_store.py)、`document_integrity.py`、`page_enrichment.py` 及 `business_core` 文档模块提供登记、解析、分块预览/应用、页面图像、单页增强和入图路由。`enrich_document_pages_work` 已移至 HTTP-free [page_enrichment_work.py](../server/graph_service/business/page_enrichment_work.py)，`ingest_document_work` 仍在 `documents_router.py`。`business_core` 提供无服务端依赖的解析、分块、来源定位与完整性契约。
- **同步模型调用准入**：[model_admission.py](../server/graph_service/business/model_admission.py) 为仍在 API 请求内同步执行的一次性模型调用（直接单页增强、教师评分）提供 SQLite 台账准入：全局与每账号并发上限、每账号滚动窗口预算、带租约的运行预留、固定脱敏拒绝与可选 `Idempotency-Key` 重放。台账复用 `BusinessRepository` 的连接与锁，表建于 `business.db`；请求身份只保存账号、操作、资源引用、规范化请求哈希与结果摘要，不保存请求内容、模型输出、端点或凭据。重放由路由重读当前持久资源并核对摘要，失败/取消/回滚释放键，过期租约不会被旧响应完成。
- **模型供应商绑定**：`provider_config.py` 为队列页增强、单轮生成与文档入图任务校验并规范化绝对 HTTP/HTTPS 有效非敏感 provider 目标（含默认 base URL 解析；拒绝 userinfo、query/fragment、非法主机/端口、内部空白与控制字符，保留显式 scheme、路径与端口）、模型 ID 与 SHA-256 配置指纹；不存储或哈希密钥。非法当前配置在路由入队前返回固定脱敏 503；队列为页增强/生成任务保留等价升级前原始有效载荷的内部请求身份以兼容幂等键与活动资源重放，持久载荷仍为规范化绑定与指纹且不影响其他任务类型；文档入图旧请求仅承认持久载荷明确记录的 `base_url`/`model_id`（及校验通过的指纹）与匹配的历史哈希，完全未绑定历史载荷（含已完成任务）固定 409，不用当前设置猜测同配置。同目标密钥轮换允许，漂移、非法当前/旧配置或不可验证状态在构造模型/图客户端前以固定脱敏原因非重试失败；文档入图未绑定历史队列载荷无法证明原 provider 配置，在构造模型/图客户端前以固定脱敏不可验证原因失败；仅持久记录 `base_url`/`model_id` 的历史载荷可按指纹校验兼容执行。
- **图谱构建与检索**：[graph_router.py](../server/graph_service/business/graph_router.py)、`graph_ingestion.py`、`graph_resolution.py`、`graph_corrections.py`、`graph_extraction_profiles.py`、`graph_review.py`、`provenance.py`、`ingestion_diagnostics.py`、`retrieval.py`、`embedding.py` 经 [zep_graphiti.py](../server/graph_service/zep_graphiti.py) 适配 Graphiti/Neo4j，提供搜索、来源核对、抽取配置版本、入图恢复、失败诊断与重试分类、端点修订、关系复核、检索与嵌入。`provenance.py` 对 episode 元数据与持久化证据核对 `author`/`source_url`/`authorization_note`/`usage_note`：完全缺少声明键的旧 episode 保持历史兼容并取登记文档声明；一旦记录任一声明键，四个字段须与登记文档精确一致（缺失字段仅在登记值为空时接受），非法或冲突值拒绝且不回写元数据。旧持久化证据缺少声明字段时按空默认值比对，仅登记声明也为空时接受；校验不回溯、不回填。
- **场景、生成与审核**：[router.py](../server/graph_service/business/router.py)、`repository.py`、`models.py`、`scenario_schema.py`、`generation.py`、[generation_router.py](../server/graph_service/business/generation_router.py) 提供模板草稿/版本/审核/发布/停用/差异、显式实例化/不可变快照、数据集任务、生成/覆盖报告/教师评分/样本状态机。`generation_templates` 持久化版本化 think 步骤与公文答案模板：内容/类型/标识/创建时间由触发器冻结，生命周期为 draft/in_review/approved/rejected/published/inactive，`enabled` 由 published 派生；`data_admin`/`system_admin` 维护与启停、`reviewer`/`system_admin` 审核并记录实际审核者/时间/意见，与场景模板共用 `scenario_review_separation` 设置，启用时提交/审核要求稳定认证用户 ID 且提交人不得自审（缺少可信提交记录须管理员重提，分离错误返回 403、缺失提交记录返回 409），关闭时保持兼容行为；创建/版本/状态迁移与追加式审计同事务；生成请求 `think_template_ref`/`answer_template_ref` 在入队前解析为精确已发布启用版本内容与版本标签并冻结入队列载荷，样本元数据保留模板 ID/注册版本/版本标签/内容快照/SHA-256/引用快照，导出白名单保留追溯字段，旧内联模板请求及历史身份哈希保持兼容。`scenario_schema.py` 定义 `scenario.template.v1` 并校验元信息、初始态势、兵力/单位、目标/约束、阶段、参数、计量单位体系与结构化来源；未知扩展键保留，旧模板缺少新字段仍可读取并在实例化时重新校验。`evidence_packages.py` 提供 HTTP-free 的 `evidence-package.v1` 不可变证据包契约：确定性规范 JSON、证据/阶段来源/场景快照/provenance 摘要、生成输入绑定与固定错误边界；生成与退回重生成在同一 SQLite 写事务内写入 `evidence_packages` 并将版本/包 ID/摘要记录到样本元数据，提交前按任务与不可变场景快照复核；样本读取、审核、退回/重生成及导出预检/正式导出重新加载包并校验 payload 哈希、schema 版本、样本证据/阶段来源/provenance 与场景快照绑定，旧无包样本保持只读兼容。审核评分集中在上述生成模块和仓储。生成请求入队在队列写事务内校验任务状态与既有样本，复用队列完整 `request_hash`/内部请求身份，并按 `resource_key` 与任务筛选读取只读样本 ID：无样本仅接受 `queued` 任务；已有样本时只承认任务 ID、当前精确样本 ID 集合和完整请求哈希同时匹配且由同一事务持久化到 `business_jobs.result` 的生成结果作为所有权证据（旧 `original_result_unavailable` 结果，以及仅相同任务号、请求哈希、尝试次数、状态、创建时间或 payload 字段齐全的作业均不构成证据），任务须处于可恢复状态；不同请求返回固定 409，缺少完整身份或可信结果锚点的旧载荷/旧样本同样固定 409 不猜测相等；拒绝发生在入队前且不调用模型、不改已有样本。worker 在构造模型或图客户端前复查同一身份与结果锚点约束；场景/版本冲突或缺少可信证据返回固定可行动错误并在首次失败即终止，保留原任务状态、进度与现存样本，即时失败对账与重启后的终态对账保持一致，固定错误文案不因凭据脱敏替换而改变分类；已与样本同事务持久化的结果仍可在未完成队列作业时崩溃恢复，既有精确幂等重放保持兼容。可选的有界覆盖缺口迭代策略（`GenerationRequest.coverage_iteration`，版本 `coverage-iteration.v1`）随请求固定进队列载荷并参与完整请求哈希；省略时载荷与哈希保持升级前形状，旧作业继续可验证。`sample_returns.py` 与 `sample_revision.py` 提供退回重生成的第一层锚点：详情读取发出强修订 `ETag`，退回必须用同一修订做 `If-Match`；审核通过后样本状态、修订和不可变退回记录在同一事务提交，退回记录保存父/根/原任务、生成所有权或前序血统、前后修订、输入清单摘要、私有原因及操作者/时间。退回后的父样本在共享 CAS 和审核/评分路由的早期检查中都被封闭，评分在创建 provider 前即拒绝。`sample_regeneration.py` 提供第二层有界队列与 worker 路径：从退回记录重建并复核冻结清单，按父样本持久化模板/模型/参数只重生成 think/answer，在同一写事务内提交至多一个确定性子样本。
- **导出与来源治理**：[exports.py](../server/graph_service/business/exports.py)、[source_policy.py](../server/graph_service/business/source_policy.py) 提供导出 manifest、归档 BLOB、到期/撤销清理和下载，`source_policy.py` 同时含 HTTP 路由和领域辅助。
- **治理状态披露**：[governance.py](../server/graph_service/business/governance.py) 为只读领域服务，[governance_router.py](../server/graph_service/business/governance_router.py) 仅做认证与范围适配，提供 `GET /api/v1/governance/status`：按角色与语料/图谱范围过滤文档、场景模板/快照、图谱范围和导出记录，公开来源/使用声明及当前可追踪删除状态（文档待审核意向/来源匹配、导出 active/expired/revoked 与载荷可用/归档、场景与图谱范围 `not_tracked`），不返回原因、操作者、存储路径或正文。服务复用文档、来源策略只读函数、删除意向读取、场景仓储和导出只读列表，不执行删除、不创建表或迁移。
- **有界保留与归档**：[retention.py](../server/graph_service/business/retention.py) 提供定时 sweep 服务、可测试服务和运维命令行（`python -m graph_service.business.retention`）：按显式截止时间、有界批次清理已过期/已撤销会话，归档并清理已对账终态任务的旧事件，归档并清理已对账终态任务行/载荷/结果/幂等别名（保留活动、在途、未对账任务及仍拥有样本的任务最新生成作业；保留窗口内幂等重放不变，归档后键可复用，`restore` 幂等恢复），归档并压缩旧导出 manifest，同时保留可重放墓碑。每次运行按排序键游标推进，畸形或未到期行不会无限阻塞后续合格行；预算用尽时报告给出 `next_cursor`，`--cursor` 可在同 cutoff 下继续；会话扫描的两个索引查询互不重叠，plan/run 都不重复计数；`plan` 在只读连接上扫描且不创建/迁移数据库、不写游标。归档文件以独占、仅属主可读写方式流式写入 `.partial`、fsync 文件和目录（首次创建的多级目录逐级 fsync 目录项）后原子改名，回读实际旁车与数据文件并绑定完整元数据、校验 SHA-256 与行数后才在同一 `BEGIN IMMEDIATE` 事务中删除源行、写归档元数据和审计；总字节、单记录、行数与读取/恢复内存均有上限，批次按实际序列化大小选最大可容纳前缀，放不下的单条记录保留并计入 `deferred`（审计归档另列事件 ID），恢复按记录流式处理。已知回滚的失败移除本次已发布文件，提交结果不确定时保留。`restore` 拒绝被更新墓碑取代的旧归档，保持归档/不可下载与撤销状态，只补齐缺失行、已存在行优先且幂等。`audit_events` 永不被自动删除或改写，只增加时间/动作索引，并提供保留完整哈希链字段、不清理的只读审计归档；`--after-event-id` 可继续上一有界前缀；审计长期轮转/备份边界由运维负责。详细保留决策见 [阶段 0 决策记录](business_decisions.md) 0.10。
- **任务队列、审计与运维**：[jobs.py](../server/graph_service/business/jobs.py)、[jobs_router.py](../server/graph_service/business/jobs_router.py)、[business_app.py](../server/graph_service/business_app.py) 提供 SQLite 任务队列（幂等键、资源互斥、活动资源重放/冲突、全局与每账号准入上限、认领、租约续期/回收、进度、取消、重试、终态）、`/api/v1/jobs` 查询/取消、聚合队列深度、追加式哈希链 `audit_events` 及禁止更新/删除触发器。`business_app.py` 是组合根，负责启动初始化、来源策略表初始化、认证请求审计中间件，并作为唯一调度所有者运行导出过期清理和有界保留 sweep（失败记录日志并在下一周期重试；缺失的懒建表类别跳过；多进程/worker 并发由 SQLite 写事务串行化）。

## 2. 当前依赖、例外与表归属

### 2.1 依赖方向（当前）

- `business_core` 以标准库、Pydantic 和自身模块为基础，并按需延迟导入 `pymupdf`/`pypdf` 解析 PDF、`pyarrow` 读写 Parquet；旧 DOC 经 `subprocess` 调用外部 `antiword`。它不导入 `server`、`graph_service`、`graphiti_core` 或 `fastapi`。`graphiti_core` 不反向引用 `business_core`、`graph_service` 或 `server`，业务侧经 `zep_graphiti` 和图谱模块调用它。AST 回归只限定 Python 导入方向，不覆盖上述可选库或外部 `antiword` 依赖。
- 纯领域、存储和队列模块（`jobs`、`document_store`、`document_integrity`、`repository`、`models`、`request_limits`、`scenario_schema`、`identity`、`exports`、`export_limits`、`generation`、`evidence_packages`、`sample_returns`、`sample_revision`、`sample_regeneration`、`graph_corrections`、`graph_extraction_profiles`、`graph_ingestion`、`graph_resolution`、`graph_review`、`provenance`、`ingestion_diagnostics`、`retrieval`、`embedding`、`page_enrichment`、`page_enrichment_work`、`owned_work`、`provider_config`、`model_admission`、`retention`、`governance`、`source_deletion`）不导入 HTTP router 或 `fastapi`/`starlette`。AST 回归扫描全部导入节点，覆盖函数内导入、相对导入和 `server.graph_service.business.*` 完整限定名，模块目录缺失或为空时测试失败，不会空跑通过。`provider_config.py` 负责队列页增强/单轮生成/文档入图任务的非敏感 provider 目标、模型与配置指纹绑定校验，并拒绝非法/含凭据或查询片段的端点；无指纹旧载荷仅在显式记录的端点和模型均可验证匹配当前设置时兼容，漂移或不可验证状态以固定脱敏原因非重试失败；`jobs.py` 以独立内部请求身份兼容升级前幂等键与活动资源重放、以持久别名保持已接受键重放，并在页码集合与固定字段一致时为旧页码顺序比对历史哈希，文档入图历史载荷仅在其持久记录 provider 字段、指纹与历史哈希均匹配时重放且完全未绑定载荷固定 409，不改变其他任务类型哈希。
- HTTP router/适配层（`auth_router`、`documents_router`、`generation_router`、`graph_router`、`jobs_router`、`router`、`governance_router` 和混合的 `source_policy`）依赖认证、领域服务、仓储、配置和 Graphiti 适配器，由 `business_app.py` 装配。业务模块没有消息总线，队列事件表即持久事件流，任务进度经 `/api/v1` 查询，不依赖浏览器长连接。

删除意向登记位于 HTTP-free `source_deletion.py`，其 `source_deletion_router.py` 作为适配层由 `business_app.py` 装配；此能力只登记待审核意向，不执行删除或启动 worker。

### 2.2 当前例外与非隔离事实

1. **worker 仍依赖 router 文件内 work 函数**：`worker.py` 从 `page_enrichment_work.py` 导入 `enrich_document_pages_work`，仍从 `documents_router.py` 导入 `ingest_document_work`、`get_document_store`，并直接 `from fastapi import HTTPException`（重试分类）；`documents_router.py` 不在纯模块扫描范围内。
2. **router 耦合与延迟导入**：`documents_router.py` 导入 `jobs_router` 的 `JobQueueDep`/`JobResponse`，`jobs_router.py` 在 `_get_document_store` 内延迟导入 `documents_router.get_document_store`。`generation_router.py`、`graph_router.py`、`source_policy.py` 导入 `documents_router.DocumentStoreDep`，`generation_router.py` 还导入 `documents_router.ModelCallAdmissionDep` 并从 `source_policy.py` 导入 `disabled_export_sources`。
3. **混合模块**：`documents_router.py` 同含 HTTP 路由与 worker work 函数，`source_policy.py` 同含 HTTP 路由与来源策略/导出撤销逻辑。`auth.py` 是 FastAPI 依赖适配层，`worker.py` 是队列编排与适配层。
4. **私有连接、锁和跨表 SQL**：`DatasetSampleRepository`、`DatasetExportRepository`、`BusinessRetention`、`source_policy`、`graph_corrections` 直接访问 `BusinessRepository._connection`/`_lock`；`BusinessUserStore` 在传入 `audit_repository` 时复用其连接与锁。`DatasetSampleRepository` 在同一个仓储事务内写 `dataset_samples` 并更新 `business_jobs.result`（同时读取 job 的 `status`/lease/`cancellation_requested` 与 payload 校验任务和样本一致性）；`document_store.py` 在 `claim_ingestion`、带 `expected_job_id`/`expected_lease_token` 的 `set_ingest_status`、页面增强写入租约校验以及终态取消/失败对账中读取 `business_jobs`；`jobs.py` 在生成终态校验读取 `dataset_samples`。`set_ingest_status` 仍用于 `ingest_document_work` 的 job/lease 围栏状态更新（完成、失败及 `allow_cancelled_lease` 取消），保留 `only_if_unclaimed` 参数但不被取消路由使用；取消路由改用 `DocumentStore.reconcile_cancelled_ingestion`。
5. **跨模块状态更新不是统一事务**：文档、队列与仓储各自持有 SQLite 连接/锁，模块间没有全局事务协调器、外键约束或 outbox。队列先在自己的事务中将取消/失败写入 `business_jobs` 终态并置 `domain_reconciled=0`；当队列返回 `cancelled` 时，HTTP 取消路由随后在独立事务同步领域状态：取消前 job 非终态时任务经 `BusinessRepository.update_task` 转为 `CANCELLED`（保留进度、错误 `Cancelled by user`，不改已 `CANCELLED`/`FAILED` 任务），`document_ingest` 调 `DocumentStore.reconcile_cancelled_ingestion`，未对账时再调 `mark_domain_reconciled`。任一步失败（如路由内领域同步抛错）都留下 `domain_reconciled=0`，由 worker 启动/轮询时的 `_reconcile_terminal_jobs` 用持久 job 类型/状态/作用域/来源快照与所有权复核后重试；取消/失败对账细节见 4.3。生成样本与任务/作业结果、来源策略与导出撤销/审计、图谱修订与旧复核清除/审计各自同事务，但模块间无全局事务。
6. **模块内局部迁移**：各模块在各自 SQLite 连接上初始化或迁移表，`source_export_policies` 由 `source_policy` 经仓储连接懒创建。没有统一迁移锁或版本编排，边界见决策记录 0.3/0.11。

### 2.3 共享表与事务归属（当前）

| 归属方 | 主要表 | 补充事实 |
| --- | --- | --- |
| `DocumentStore` | `business_documents`、`business_graph_embedding_profiles`、`business_graph_extraction_profiles`、`business_graph_extraction_profile_pins` | 本地文件由 `storage_path` 管理，与 SQLite 元数据分离；取消/失败对账在文档事务内重读 `business_jobs` 行并校验状态、作用域、所有权及来源快照，生产边界见 [业务部署基线](business_deployment.md)。 |
| `SQLiteJobQueue` | `business_jobs`、`business_job_events`、`business_job_queue_migrations` | 保存任务、持久事件和队列迁移状态。 |
| `BusinessRepository` | `scenario_templates`、`scenario_snapshots`、`generation_templates`、`evidence_packages`、`dataset_tasks`、`dataset_samples`、`dataset_sample_returns`、`dataset_sample_return_children`、`dataset_exports`、`graph_relation_reviews`、`graph_relation_endpoint_corrections`、`graph_relation_endpoint_provenance`、`audit_events`、`schema_migrations` | 初始化并主要管理这些表。`save_graph_relation_review` 同事务检查端点修订、写复核并写审计，`scenario_snapshots`、`audit_events`、修订表及退回/子血统表有不可变/追加触发器；`generation_templates` 触发器冻结版本内容/类型/标识/创建时间并禁止删除，生命周期状态与审计同事务更新；`evidence_packages` 触发器禁止更新/删除并按样本唯一绑定包 ID/规范 payload/SHA-256，加载时重新校验哈希与结构。退回表的 `parent_sample_id`、`request_key` 唯一，子表 `return_id` 唯一，保证一个父样本至多一次退回、每个退回至多一个子样本。 |
| `source_policy.py` | `source_export_policies`（经仓储连接懒创建） | `set_source_export_policy` 同事务写策略、按 manifest 来源扫描/撤销并清空 `dataset_exports`、写审计，`disabled_export_sources` 为只读辅助。 |
| `source_deletion.py` | `document_deletion_requests`（经仓储连接懒创建） | 在同一 `BEGIN IMMEDIATE` 内重读并验证文档来源快照、执行范围授权、插入待审核请求并写审计；读取在一个快照中核对文档与请求。只登记意向，不删除数据。 |
| `governance.py` | 无自有表；只读文档、来源策略、删除意向、场景快照与导出记录 | `list_governance_status` 只读组合 `DocumentStore.list`、`read_document_deletion_request`、`get_source_export_policy`（适配层注入）、`list_templates_page`/`list_snapshots` 与 `DatasetExportRepository.list_manifests`；不创建或迁移表，不执行删除。 |
| `BusinessUserStore` | `business_users`、`business_sessions`、`business_login_attempts` | 传入 `audit_repository` 时复用仓储连接和锁，会话角色和范围按请求读取。会话上限、淘汰与自助改密/撤销见 2.4。 |
| `BusinessRetention`（经 `BusinessRepository` 连接；同步 sweep 由 `business_app.py` 调度） | `business_sessions`（仅删除不可用行）、`business_job_events`（归档后删除受保护范围外的旧事件）、`business_jobs`（仅归档并删除已对账终态行及其载荷/结果与幂等别名）、`business_job_idempotency_aliases`（仅随终态任务行清理）、`dataset_exports`（仅已归档 manifest）、`business_retention_archives`、`dataset_export_manifest_tombstones` | 不删除 queued/running/retry_wait 或未对账任务、仍拥有样本任务的最新生成作业、活动导出或审计事件；每批在同一 `BEGIN IMMEDIATE` 内重查保护条件，归档文件校验通过后才清行。 |

### 2.4 会话上限与自助账户管理（当前）

`BusinessUserStore` 对每个账户最多保留 10 个有效会话（未撤销且未过期）。登录在同一 `BEGIN IMMEDIATE` 事务内插入新会话，并按 `created_at`、`token_hash` 顺序撤销最旧的多余会话，因此并发登录串行化且不会超过上限；已过期或已撤销的会话不占名额，刚签发的会话不参与本次淘汰。`business_sessions.session_id` 是迁移补列的不透明描述 ID，不是凭据。

上限在签发（登录）时执行，不做启动时批量清理：历史账户可能已有超过上限的有效会话，它们保持可用，直到下一次成功登录在同一事务内把多余的最旧会话淘汰到上限。淘汰用集合式更新，只投影并撤销需要失效的 `token_hash`，不把全部历史有效行读入内存，保留相同的 `created_at`、`token_hash` 排序和新签发会话保护。

自助接口只要求已认证，不扩大管理员权限：

- `GET /api/v1/auth/sessions`：列出调用者自己的有效会话，只含 `session_id`、创建/到期时间和 `current` 标记，不返回 bearer token、token 摘要、密码哈希或其他账户的数据。
- `DELETE /api/v1/auth/sessions/{session_id}`：撤销调用者自己的单个会话；撤销当前会话会立即使其失效，其他账户的会话 ID 返回 404。
- `POST /api/v1/auth/sessions/revoke-others`：撤销调用者除当前会话外的其他有效会话。
- `POST /api/v1/auth/password`：校验现有密码后改密，保留当前会话并撤销其他有效会话；并发改密以事务内哈希复核为准，不覆盖管理员重置。「当前密码错误」保持既有 400 反馈。

依赖在把工作交给线程池前校验 bearer 会话，但排队期间并发的退出、管理员停用、会话淘汰或过期都可能使其失效。因此撤销/改密写操作在自己的 SQLite 写事务内再次校验：调用者会话必须仍属于同一活跃账户且未过期、未撤销；否则返回既有的固定 401（`business session is invalid or expired`），不做部分写入、不写审计，CAS 失败与审计失败仍整体回滚。

`POST /api/v1/auth/password` 的请求校验失败（缺字段、类型错误、多余字段、非法 Unicode、JSON 解码失败）统一返回固定消息 `invalid password change request`，不回显字段名、输入值或上下文；凭据编码失败也只返回固定策略文本，不透传原始 `ValueError`。其他接口的校验响应不变。

自助写操作在各自事务内写审计并在审计失败时回滚，审计不含密码、token 或摘要。

## 3. 今后规则（拟议，尚未全部落实）

以下用于收敛 TODO 1.16/1.17。当前不符合的例外见 2.2，不能通过放宽规则把现状写成完成。

- `business_core` 保持纯领域和数据契约，不依赖服务端、FastAPI、HTTP 或 Graphiti，`graphiti_core` 不反向依赖业务模块。
- 纯领域、存储和队列模块不得导入 HTTP router 或 FastAPI，HTTP 适配层反向依赖需移除。worker 应调用不位于 router 文件的 work 函数或应用服务，不再导入 `documents_router`。
- 拆分混合模块，把 `documents_router` 的 work 函数和 `source_policy` 的领域事务逻辑移出 router。`jobs_router` 与文档依赖经应用服务或明确公共接口注入，避免延迟导入 router。
- 明确表的写入所有者。跨模块读写必须经过公开仓储或应用服务 API，禁止访问其他模块的 `_connection`、`_lock` 或私有表。跨模块需要原子性时显式定义共享事务边界或领域服务，或采用可恢复的 outbox/saga 与幂等重放，不能依赖连接共享。
- 按模块补齐 API/事件 schema、错误语义、兼容性策略和契约测试。新增状态、事件类型、字段或改变取消/终态语义时同步更新客户端、OpenAPI、契约测试和兼容说明。
- 继续采用模块化单体加 worker，不预设微服务拆分。出现明确独立扩展或隔离需求后再评估部署单元，见决策记录 0.2/0.11。

## 4. `/api/v1/jobs` v1 契约

以下按 [jobs_router.py](../server/graph_service/business/jobs_router.py) 与 [jobs.py](../server/graph_service/business/jobs.py) 当前代码核准，回归见 [test_business_jobs.py](../server/tests/test_business_jobs.py) 和 [test_business_module_contracts.py](../server/tests/test_business_module_contracts.py)。这是当前 v1 契约，不表示已有正式部署、浏览器兼容矩阵或全量验收。`business_app.py` 关闭外部文档入口，`docs_url`、`redoc_url`、`openapi_url` 均为 `None`，内部仍通过 `app.openapi()` 校验 schema。

### 4.1 路由、认证、权限与隔离

| 方法与路径 | 作用 | 认证与权限 |
| --- | --- | --- |
| `GET /api/v1/jobs` | 列出可见近期任务，支持重复 `status`、`job_type`(1–100 字符)、`limit`(1–1000，默认 100)、`offset`(≥0，默认 0)。响应仍为任务数组，并带 `X-Total-Count`/`X-Limit`/`X-Offset`/`X-Next-Offset` 分页头。 | 任意已认证角色，按范围过滤。 |
| `GET /api/v1/jobs/queue-depth` | 返回聚合队列深度（queued/running/retry_wait/active）、最老可领取等待时长（秒，可空）、过期运行租约数、未对账终态数、调用者自己的活动任务数和配置上限；不按用户或范围拆分。 | `data_admin`、`system_admin`，否则 403。 |
| `GET /api/v1/jobs/{job_id}` | 查询单个任务公开状态。 | 任意已认证角色，不可见返回 404。 |
| `GET /api/v1/jobs/{job_id}/events` | 查询持久事件，`limit`(1–1000，默认 100)取最近窗口或配合 `before_event_id`(≥1) 向更早历史延续，按 `event_id` 升序；响应带 `X-Total-Count`/`X-Limit`/`X-Has-More`/`X-Next-Before-Event-Id`。 | 任意已认证角色，不可见返回 404。 |
| `POST /api/v1/jobs/{job_id}/cancel` | 请求取消或立即取消 queued/retry_wait 任务。 | `data_admin`、`data_preparer`、`system_admin`，否则 403。 |

- **任务列表分页**：`GET /api/v1/jobs` 保持既有 `JobResponse[]` 响应体，新增可选 `offset` 与响应头，因此旧客户端仍可原样解析数组。服务端先应用状态/类型过滤、调用者图谱/语料范围可见性并排除无法解码的损坏行，再按 `updated_at DESC, job_id DESC` 稳定排序后按 `offset`/`limit` 切片；`X-Total-Count` 是同一可见且可解码集合的总数，`X-Limit`/`X-Offset` 回显生效参数，`X-Next-Offset` 仅在仍有更早可见任务时返回。不可见任务不进入条目、总数或偏移计数；`offset` 超过总数返回空数组且仍带总数和偏移头。负 `offset`/非法整数返回 422。
- **任务事件延续**：`GET /api/v1/jobs/{job_id}/events` 保持既有按 `event_id` 升序的 `JobEvent[]` 响应体。默认返回最近最多 `limit` 条；传入 `before_event_id` 返回严格早于该事件 ID 的最近最多 `limit` 条，作为稳定的更早历史游标。响应头 `X-Total-Count` 为该可见任务的全部事件数，`X-Limit` 回显上限，`X-Has-More` 为 `true`/`false` 表示返回窗口之外是否仍有更早事件，`X-Next-Before-Event-Id` 仅在 `X-Has-More: true` 时给出下一次更早页的游标。游标早于最旧事件时返回空数组且 `X-Has-More: false`；不可见任务仍返回 404 且不返回任务或事件数据。非法 limit/游标返回 422。
- **认证**：五条路由要求 `Authorization: Bearer <token>` 会话。缺失或非 bearer 返回 401 `business login required`，无效、过期或撤销会话返回 401 `business session is invalid or expired`，均带 `WWW-Authenticate: Bearer`。
- **取消授权顺序**：先检查角色，再查找任务或检查可见性。无权限角色对任何合法 UUID（包括不存在或隐藏任务）返回 403 `insufficient business role`。
- **可见性**：`_require_access` 要求 `payload.graph_scope` 为字符串，否则所有角色（含管理员）返回 404。非 `data_admin`/`system_admin` 须匹配 `graph_scopes`，`all_scopes=true` 对其隐藏。语料范围取 `payload.corpus_ids`，缺省时若 `payload.corpus_id` 为字符串则取 `[corpus_id]`，必须是字符串列表且为调用者 `corpus_ids` 子集，否则 404。管理员可跨图谱/语料，但仍需字符串 `graph_scope`。
- **隐藏与列表**：不存在、越权、越范围或缺少可判定范围的隐藏任务统一返回 404 `{"detail": "job not found"}`，不返回 payload、错误、结果或事件内容。列表跳过隐藏任务并继续扫描补足 `limit`，排序 `updated_at DESC, job_id DESC`。

### 4.2 返回字段与内部字段边界

`JobResponse`（列表/详情/取消）字段为 `job_id`（UUID）、`job_type`、`task_id`、`document_id`、`status`、`progress`、`stage`、`error`、`result`、`cancellation_requested`（布尔）、`cancellation_effective`（布尔）、`cancellation_reason`（可空字符串）和 `page_numbers`。其中 `task_id`/`document_id` 可空且来自 payload，`stage`/`error` 可空，`result` 为可空对象，`page_numbers` 为可空整数数组且仅 payload 中为列表时返回。`status` 运行时取 `JobStatus` 字符串值，OpenAPI 生成为普通 `string`。`cancellation_requested` 在运行中非最终阶段收到取消请求时置 `true`；任务转为终态 `cancelled`（含 queued/retry_wait 立即取消和 worker 边界取消）后仍为 `true`，`succeeded` 完成时清零，`failed` 终态为 `false`，因此不能据此判断任务仍在运行。`cancellation_effective`/`cancellation_reason` 在取消响应中给出本次请求是否生效及机器码原因：queued/retry_wait 与过期运行租约立即取消为 `true`/`cancelled`；运行中非最终阶段接受请求为 `true`/`cancellation_requested`（重复请求为 `cancellation_already_requested`）；运行中最终阶段保护为 `false`/`final_stage`；终态 `cancelled` 重复请求为 `true`/`already_cancelled`；终态 `succeeded`/`failed` 为 `false`/`already_succeeded`、`already_failed`。列表/详情投影当前取消状态：已取消为 `true`/`cancelled`，运行中非最终阶段且 `cancellation_requested=true` 为 `true`/`cancellation_requested`，其余为 `false`/`null`。`cancellation_reason` 仅使用固定机器码，不包含账号、范围或载荷。

`JobResponse` 不返回内部字段 `payload`、`request_hash`、`attempt`、`max_attempts`、`domain_reconciled`、`idempotency_key`、`resource_key`、`actor_subject`、`lease_owner`、`lease_token`、`lease_expires_at`、`available_at`、`created_at`、`updated_at`。`result` 和公开错误 `error` 会返回，模型未设置 `additionalProperties: false`，由 `response_model` 只序列化声明字段。

`QueueDepthResponse` 字段：`active`、`queued`、`running`、`retry_wait` 只统计活动状态（queued/running/retry_wait）且保持精确；`oldest_claimable_waiting_age_seconds` 为观测时刻已可领取（`available_at <= now`，与领取边界相同）的 queued/retry_wait 任务中最早可用时间的秒数（浮点，保留存储微秒精度），无可领取等待任务时为 `null`；`expired_running_leases` 为 `lease_expires_at <= now` 的 running 任务数（与领取/续租相同的 UTC ISO 文本边界）；`unreconciled_terminal` 为 `domain_reconciled = 0` 的终态任务数（succeeded/failed/cancelled），不解析 payload，因此包含损坏行；该计数精确、不设上限，未对账部分索引只覆盖未对账行，读取不随已对账历史增长。三个新增指标在同一条 SQL、同一观测时钟下读取，属于同一快照。`actor_active` 是调用者自己的活动任务数，`active_limit`/`actor_active_limit` 是配置上限（未配置为 `null`）。响应只含聚合数，不含任务、用户、范围或错误标识。

`JobEvent` 字段固定为 `event_id`、`job_id`、`event_type`、`status`（`JobStatus` 枚举）、`stage`（可空）、`progress`（0–100）、`attempt`（≥0）、`detail`（可空对象）和 `occurred_at`（日期时间）。模型设置 `extra='forbid'`，OpenAPI 为 `additionalProperties: false`。`detail` 是 worker 写入的阶段/进度诊断（如已完成分块、页或样本计数；入图失败/重试事件可带 `error_code`、`failure_stage`、`retryable`、`error_summary`、`guidance`、`document_id`、`chunk_id`、`page_start`、`page_end`），不是内部 payload 通道。文档 API 响应新增可选 `ingest_diagnostic`（固定脱敏模型：`code`、`stage`、`retryable`、`summary`、`guidance`、可空 `document_id`/`chunk_id`/`page_start`/`page_end`），持久化于文档 payload，旧记录默认 `null`。API 不返回任务队列行的 payload、租约和幂等字段。

### 4.3 状态、事件、阶段与取消

- **任务状态**：`JobStatus` 为 `queued`、`running`、`retry_wait`、`succeeded`、`failed`、`cancelled`，终态是 `succeeded`、`failed`、`cancelled`。`cancellation_requested` 的完整语义见 4.2，终态 `cancelled` 任务通常仍返回 `true`。
- **持久事件类型**（队列实际产生）：`enqueued` 入队（幂等/资源重放返回已有任务且不新增事件），`claimed` 认领，`lease_reclaimed` 过期租约回收后重领，`progress` 持租约更新阶段/进度并带 `detail`，`retry_scheduled` 可重试失败转 `retry_wait`，`cancellation_requested` 运行中非最终阶段收到取消请求，`cancellation_ignored` 运行中最终阶段或终态任务收到取消请求但未改变状态（`detail.reason` 为固定机器码），`cancelled` 立即取消或 worker 边界/过期回收落实，`authorization_revoked` 领取后重新授权失败落实取消（`detail.reason` 为固定机器码），`succeeded` 完成（进度 100、清错误），`failed` 不可重试/重试耗尽/最终租约过期，`legacy_duplicate_retired` 旧库迁移退役重复活动任务。
- **阶段**：`stage` 是自由字符串或 `null`，无服务端封闭枚举。`update_progress` 要求非空且不超过 100 字符，进度 0–100 且不能倒退。当前实际写入 `document_ingest` 的 `ingesting`/`ingestion_chunk_failed`/`completed`，`page_enrichment` 的 `page_enrichment`/`completed`，`dataset_generation` 的 `retrieving_coverage_evidence`/`generating_questions`/`generating_answers`/`review`。
- **活动资源与准入**：`resource_key` 在活动状态（queued/running/retry_wait）唯一；完全相同的幂等/活动资源请求重放原任务且不新增事件，同资源不同请求抛活动资源冲突。`document_ingest` 按文档、`page_enrichment` 按文档与规范化页码集合建立身份；页增强另在同一写事务内拒绝与同文档活动任务重叠的批次（空集合视为全部待增强页面）。旧库迁移的活动重复行以 `resource_identity` 精确参与解析，规范行终态后仍阻止同身份新任务。显式幂等键绑定为主键或有界持久别名（每任务最多 8 个），任何已接受键在终态后仍重放，超限抛固定冲突。页增强旧请求在页码集合与文档/范围/provider 目标/模型均匹配时，以持久载荷的历史页码顺序重算历史哈希；文档入图旧请求仅在持久载荷明确记录 `base_url`/`model_id`（及可选校验指纹）且与当前请求规范化 provider 指纹一致时重算匹配历史哈希，完全未绑定历史载荷（含已完成任务）固定 409；不匹配仍抛冲突，历史不被改写。全局活动积压与每账号活动工作在写事务内、重放查询之后、入队钩子/插入/事件之前检查；超限分别抛全局容量或账号配额错误。旧行 `actor_subject` 为空时只计入全局积压。决策与默认值见 [阶段 0 决策记录](business_decisions.md) 0.3。
- **领取后重新授权**：三类异步任务的持久载荷记录服务器签发的稳定账号 ID `actor_user_id`；该字段不属于请求身份，幂等/活动资源重放与既有请求哈希不变。worker 在每次认领和重试时、在构造 provider/图客户端或产生领域副作用前，按 ID 重新读取当前活动账号的角色、图谱与语料范围（不使用可变用户名），并复用路由的角色集合与 `require_graph_scope`/范围收窄规则。有效语料为排队范围与当前分配的交集（`None` 表示全部）：排队全范围而账号降级时收窄，排队显式范围而账号仍为管理员时不扩大。账号停用/缺失、角色或图谱范围撤销、有效语料为空时，任务以固定脱敏错误和 `authorization_revoked` 事件取消，历史载荷/结果/事件保留。缺少 `actor_user_id` 的旧活动任务在配置了身份存储时取消并要求重新提交；未配置身份存储的隔离合成夹具保持原语义。重放任务始终按原持久 actor 授权，不继承重放者权限。
- **FR-12 差距**：`TaskStatus` 已定义 `parsing`、`ingesting`、`question_generation`、`think_generation`、`answer_generation`、`scoring`、`review`、`export`、`failed` 等值，但 job `stage` 目前只由 worker 写入上述子集。`parsing`/`scoring`/`export` 仍是同步请求内工作，不是可恢复队列阶段，`failed` 是 `JobStatus` 而非 stage。客户端需展示未知 stage，前端已有回退显示。
- **最终阶段保护**：最终阶段当前为 `review` 和 `completed`。运行中任务处于这两个阶段时忽略取消请求，不新设置 `cancellation_requested`，但追加 `cancellation_ignored` 事件（`detail.reason=final_stage`）并允许完成。
- **取消语义**：
  - 终态任务再次取消返回原任务；运行中任务已在最终阶段时同样原样返回，但追加 `cancellation_ignored` 事件；对终态 `cancelled` 的 `document_ingest` 路由仍会带受限释放标志调用幂等文档对账，但不改写后续工作。
  - `queued`/`retry_wait` 立即转 `cancelled`：队列事务置 `domain_reconciled=0`、`cancellation_requested=true` 并追加 `cancelled` 事件，返回 `cancelled`。若取消前 job 尚非终态，路由把 payload 中字符串 `task_id` 对应且状态不是 `CANCELLED`/`FAILED` 的任务更新为 `CANCELLED`，保留进度，错误文本 `Cancelled by user`；`document_ingest` 调 `DocumentStore.reconcile_cancelled_ingestion`（不再使用旧的 `set_ingest_status` 路径），随后在 `domain_reconciled=0` 时调 `mark_domain_reconciled`。
  - `running` 且非最终阶段只设 `cancellation_requested=true` 并追加 `cancellation_requested` 事件，仍返回 `running`；路由此时不改任务/文档也不标记对账。worker 在检查点、续租、进度、完成或失败边界看到取消后经队列事务转 `cancelled`，随后同步任务和文档状态（`_record_cancellation`）；生成样本持久化事务也拒绝已请求取消的 job，避免写入样本或结果。运行中重复取消不重复追加事件；`review`/`completed` 最终阶段保护见上条。
  - **文档取消对账边界**：`reconcile_cancelled_ingestion` 在文档存储自己的事务中重读 `business_jobs` 行，要求 `job_type=document_ingest`、`status=cancelled`、payload 的文档/语料/图谱范围有效且与文档一致。若文档仍为 `processing`，只要求 `document.ingest_job_id` 等于该 job ID（同一 job 租约过期重领/切换仍可对账，已被后续 job 占用则保留），标记 `failed`、错误 `Ingestion cancelled by user` 并清空所有权；若取消发生在 `ingest_document_work` 中，work 函数会先用带 `expected_job_id`/`expected_lease_token` 与 `allow_cancelled_lease=True` 的 `set_ingest_status` 标失败再抛出，worker 终态对账覆盖租约切换等残余情形。若文档非 `processing`，仅当调用允许释放未认领文档（路由 `release_unclaimed=not was_terminal or not cancelled.domain_reconciled`，worker 默认 `true`）、job 没有 `lease_token`、文档状态为 `not_started`（路由初次取消另允许 `failed`，`release_failed=not was_terminal`）、文档无 `ingest_job_id`/`ingest_lease_token`，且载荷带 `source_snapshot_sha256` 时文档仍与快照摘要一致（旧载荷缺该字段保持未固定兼容）才标记失败；完成、被后续 job 占用、越范围或来源变更的文档，以及重复取消/worker 默认对账遇到的既有 `failed` 文档保持不动。
  - **失败对账边界**：`reconcile_failed_ingestion` 仅在 job 终态 `failed`（含最终租约过期）时释放仍由该 job 占用的 `processing` 文档（要求 `ingest_job_id` 匹配），写入脱敏后的错误并标 `failed`，保留页面、来源块和分块，允许重新提交，不自动重试；不处理未认领、已完成或属于其他 job 的文档。worker 每次 `run_once` 开头调用 `_reconcile_terminal_jobs`，并在完成/取消/异常路径直接同步或再次调用该方法；`domain_reconciled=0` 的终态任务幂等重试：`cancelled` 走任务取消同步或文档取消对账，`failed` 走 `dataset_generation` 任务失败同步（脱敏错误）或 `document_ingest` 失败对账；单条失败记录日志并保留 `domain_reconciled=0`。已存终态记录逐条解析对账，损坏的 payload/UUID/时间/模型字段记录（含 SQLite 允许为 NULL 的 TEXT 主键）会被隔离跳过；原始分页以 NULL 归一化键加 rowid 作为稳定总序，保持健康任务的 `updated_at`/`job_id` 时序并避免同时间戳的损坏行让游标跳过健康记录；队列仅输出跳过数量、错误类型计数和 rowid 跨度的脱敏汇总，并按队列实例限频（默认每 60 秒最多一条，不记录载荷、job_id 或凭据），保留 `domain_reconciled=0` 供人工修复，不静默标记为已对账，也不会在批量边界阻塞后续健康记录；该隔离不自动修复存储行，损坏的 queued/running 记录及经 API 读取的损坏任务仍走原有严格认领、分发与校验路径。普通异常路径先经队列 `fail` 并同步 `dataset_generation` 任务：`retry_wait` 时任务回 `QUEUED`、进度 0，终态 `failed` 时任务转 `FAILED`（脱敏错误）。任务同步只在该 job 仍是该任务最新 generation job 且任务处于 queued/问题/think/答案生成状态时执行，因此旧 job 的终态对账不会覆盖更新 job 的状态，也不会改写 `review`/`completed` 等已提交输出。`page_enrichment` 没有额外的终态领域状态：页面只经租约围栏写入，对账不删除已提交页面。
  - 取消/失败与领域状态同步不是单一跨模块事务：队列事务先落终态，领域同步在独立事务执行并通过 `domain_reconciled` 补偿重试；当前没有 outbox 或全局事务协调器，取消路由中的领域同步异常不会回滚已取消的队列 job。

### 4.4 生成作业的业务失败诊断

`dataset_generation` 存在两类不同的“失败”：作业本身 `failed`/`cancelled`，由队列重试耗尽、异常或取消产生；以及作业 `succeeded` 但 `result.status=failed`、`result.sample_ids=[]`、`result.question_count=0`，同时业务任务已更新为 `TaskStatus.FAILED` 并记录 `error`。后者来自 [generation.py](../server/graph_service/business/generation.py) 在以下三个无样本业务停止原因返回诊断结果而不抛异常；worker 以正常返回值完成队列作业（生成服务以 `defer_task_failure=True` 自行落任务失败）：

- `no_verified_graph_evidence`（前端显示“未检索到已验证图谱证据”）：配置目标初检未返回任何通过来源与复核/修订过滤的图谱证据；任务错误为 `No verified graph evidence was retrieved for any coverage goal.`，不调用问题生成。
- `no_usable_questions`（“未生成可用问题”）：至少一个目标有证据并调用了问题生成，但问题生成只返回空列表或空白项，所有匹配目标没有任何可用问题（非法 JSON 等解析异常走作业失败而非此诊断）；任务错误为 `No usable questions were generated for any matched coverage goal.`。
- `no_supported_samples`（“候选题均无可检索支持证据”）：已生成候选题，但每个问题在答案生成前的二次检索都没有可用支持证据；任务错误为 `No generated question had retrievable evidence for answer generation.`，不调用 think/答案生成。

三个失败诊断在返回前先执行取消检查（取消优先，抛出 `JobCancelledError`，不产生 failed 诊断或样本），再标记任务 `FAILED` 并返回结果；不写 `dataset_samples`、不进入 `review` 阶段、不更新任务为 `REVIEW`。结果保留配置目标覆盖：`coverage_goals` 为配置目标（未配置时默认 `['scenario-relevant graph evidence']`），`coverage` 逐目标给出命中、检索证据数、生成问题数、近重复/无证据过滤数、入库样本数与 `no_evidence`/`no_questions`/`no_supported_samples`/`covered` 状态，`uncovered_goals`、`candidate_coverage_units`、`covered_coverage_unit_ids`（失败时为空）、`uncovered_coverage_unit_ids`、`coverage_scope='configured_goal_retrieval_results'`、`coverage_exhaustive=false` 和 `coverage_note` 仍返回；`coverage_note` 只包含错误摘要、停止原因和仅覆盖配置目标的声明。失败时 `candidate_coverage_units` 的 `label` 全部置空，只保留 `unit_id`/`unit_type`/`graph_scope`/`source_id`/`evidence_source_ids`/`evidence_ref_sha256`，不返回事实文本、来源摘录或被拒问题文本。

可选的有界覆盖缺口迭代（`GenerationRequest.coverage_iteration`，版本 `coverage-iteration.v1`，默认省略）不改变上述失败诊断：省略时保持历史单轮路径与请求哈希；提供时固定进排队请求、身份哈希与结果回显，字段为 `max_rounds_per_goal`（1–4，默认 2）、可选 `max_candidate_attempts`（1–200）与 `coverage_threshold`（0–1，默认 1）。`question_count` 始终是最终入库样本上限；候选尝试是独立上限，缺省为 `question_count × max_rounds_per_goal`，配置值更小时取配置值。每个目标每轮最多一次问题生成调用，调用的目标数量不超过该目标剩余入库预算、全局剩余预算与剩余候选尝试三者的最小值；轮次用尽、候选尝试用尽、问题预算用尽或所有匹配目标的单元覆盖比例达到阈值时停止，停止原因分别为 `retry_budget_exhausted`、`candidate_attempt_budget_exhausted`、`question_budget_exhausted`、`coverage_threshold_met`（若仍有未命中目标则保留 `coverage_goals_unresolved`）。单元覆盖只由配置目标初检得到的已验证关系单元与该目标已入库样本答案二次检索得到的单元交集计量，比例以万分位整数比较（阈值按十进制表示四舍五入到 1/10000），绝不由候选初检单独推定；未支持的候选问题不入库，范围/快照在补轮中不重新绑定，取消检查保持优先。结果另带 `coverage_iteration` 回显、`question_generation_call_count`、`candidate_attempt_count`、`candidate_attempt_limit`，逐目标带 `generation_rounds`、`candidate_attempt_count`、`coverage_threshold_met`；`coverage_exhaustive` 恒为 false，这只表示已测量候选覆盖，不代表人工接受或全图覆盖。旧结果缺少这些字段时按默认值读取。

生成结果另含 `relation_type_coverage` 与 `source_coverage`：仅从配置目标候选 `graph_edge` 单元按已验证 `relation_name` 和主来源 `document_id` 汇总候选/已覆盖/未覆盖单元及计数，按标识确定排序；缺失关系名或文档标识的单元不推断、不归入对应清单；输出受既有候选上限约束且非穷尽。旧存储结果缺少这两个字段时按空列表校验兼容；失败诊断同样只返回这些已授权候选标识，不返回事实标签或正文。

前端展示（[generation-results-state.js](../frontend/src/generation-results-state.js) 与 [main.jsx](../frontend/src/main.jsx)）：

- 成功作业返回 failed 结果时恢复“最近生成结果”，toast 提示“未生成样本：请查看覆盖报告和停止原因”，标题状态显示“处理失败”，并在覆盖详情前显示“未生成样本原因：<中文停止原因>”；未知停止原因原样回退，缺失字段显示“不可用”而非 0。
- 指标区分“有效候选数”（各覆盖目标 `generated_question_count` 之和，不是关系单元数）、“问题生成调用”（`question_generation_call_count`）、“候选尝试”（`candidate_attempt_count / candidate_attempt_limit`）、“二次检索证据”（`retrieved_evidence_count`，只统计逐问题答案生成的二次检索，不含目标初检）和“已入库样本”（`sample_ids` 长度；旧结果缺该字段时才回退 `question_count`）；另列近重复过滤、无证据问题与场景快照。覆盖详情显示“X / Y 个关系单元，Z 个未覆盖”、停止原因、未覆盖配置目标、未覆盖关系单元（失败时无事实标签，只显示单元 ID）、回显的覆盖迭代策略与逐目标覆盖表（含单元覆盖与轮次）。
- 生成任务失败同样经过有限公开目录：worker 将异常映射为固定阶段（任务准备、图谱检索、生成问题、生成分析内容、生成答案、样本校验、样本保存）、稳定错误码、是否可重试与固定处理建议，写入 Job/Task 的 `error`；前端按错误码映射中文摘要与建议，未知码使用固定泛化文案而不回显服务端任意文本，并提供复制脱敏诊断入口。对应回归见 [test_business_generation_diagnostics.py](../server/tests/test_business_generation_diagnostics.py) 与 [generation-diagnostics.test.js](../frontend/tests/generation-diagnostics.test.js)。

### 4.5 文档入图失败诊断与重试分类

入图异常在来源处分类并携带 `IngestionDiagnostic`，worker 仅对该显式诊断使用来源给出的是否可重试结论，不改变其他任务类型的通用重试规则。`documents_router.py` 的预检失败（文档缺失/范围不匹配、来源或快照完整性、嵌入/抽取配置、前置条件）与分块处理失败均转成固定错误码、阶段、可空文档/分块定位、摘要和修复建议；仅稳定标识（受限字符集）与页码进入诊断，不包含原始供应商响应、文档正文、章节标题、URL 或凭据。`graph_ingestion.py` 标记图谱查询/写入/校验阶段，并把已有事实内容、来源或范围冲突定义为确定性冲突错误。

- **确定性失败（不自动重试）**：模型拒绝、模型输出 JSON 结构/内容校验失败（含无效 JSON 或结构异常）、模型 4xx 认证/请求拒绝、来源快照/完整性校验失败、嵌入/抽取配置漂移、向量维度冲突、入图前置条件失败、模式范围冲突、图谱状态歧义（不重复抽取）等。
- **临时失败（保留有界重试）**：429、5xx、连接/超时、空响应、以及通用图谱读写暂时失败，仍按队列 `max_attempts` 与退避/`Retry-After` 重试；取消、租约围栏与现有范围/来源检查不改变。
- **展示**：文档列表/详情和入图任务进度展示失败阶段、错误码、可用的文档/分块/页码、是否可重试及处理建议，并提供复制脱敏诊断文本入口；处理记录/日志展示事件与诊断码，不展示原始错误文本。前端仅按已知错误码映射中文文案，未知码使用固定泛化文案而不回显服务端任意文本。对应回归见 `server/tests/test_business_ingest_failure_diagnostics.py` 与 `frontend/tests/ingestion-diagnostics.test.js`。
- **公开错误映射**：文档登记解析失败只返回固定文案：加密 PDF 为 422 `PDF is encrypted and requires a password`；资源耗尽或双解析回退失败为 503 `PDF parsing temporarily unavailable`；其他 PDF 解析异常为 422 `PDF could not be parsed; the PDF may be corrupt or unsupported`；文本解析的 `DocumentParseError` 仅在消息属于有限可信诊断目录（已知 DOC/DOCX/text 损坏、缺依赖、编码等固定模板）时公开，其余（包括已注册适配器抛出的自由文本）统一为 422 固定通用文案，暂存路径脱敏只作纵深防御。其他文本解析异常为固定 422/503 文案。worker 写入 Job 公开 `error` 时只保留结构化 `IngestionDiagnostic`（按既有 catalog 重建摘要/建议）、固定生成请求冲突/模型配置前置消息、已知固定队列/超时/取消/授权消息和类型化存储结果校验消息；其他 `ValueError`/`HTTPException` 按异常类型与 HTTP 状态映射为固定文案，429 文案不承诺自动重试但保留 `Retry-After` 与既有重试判定。原始异常文本不进入响应或 job error，日志只记录操作、阶段、异常类型与状态等有界字段。
- **历史 Job 读取投影**：`jobs_router.job_response`（list/get/cancel/enqueue 幂等回放共用）只读投影已存 `job.error`：目录内固定消息、与 catalog 完全一致的结构化诊断、以及有界 provider HTTP 状态原样保留；无法核验的历史行（含修复前写入的任意异常文本）返回固定通用文案。投影不改写数据库中的历史 job/result、事件、状态、hash、审批或权限，也不做迁移或清理；每次按行内存投影，不增加列表 N+1。worker 把终态 job 对账到内部 Task/Document 时使用同一投影，因此未经验证的历史异常不会经对账变成新的公开错误；既有 task/document DTO 与任意 result payload 不在本修复范围内。

### 4.6 HTTP 错误、OpenAPI 与版本演进

- 4.1 说明 401、403、404 的触发条件与固定 detail。非法 UUID、越界 `limit`、负或非整数 `offset`、非法 `before_event_id`、未知 `status`、空或超长 `job_type` 等参数校验返回 422 `HTTPValidationError`。jobs 路由不返回 409，创建接口的幂等/资源冲突由各自创建路由处理。
- `business_app.py` 的请求审计中间件在已认证 `/api/v1` 请求的 handler 返回响应后写请求级审计（actor、method、path、status）。审计落库失败时按 HTTP 方法区分，属于应用级中间件语义，不在 jobs 路由 OpenAPI 响应声明内：
  - **安全方法**（`GET`、`HEAD`、`OPTIONS`、`TRACE`）保持既有 fail-closed 契约：返回 503 `business audit record could not be persisted`，不返回 handler 响应。安全请求重试不会重复副作用，敏感读取也不应在无审计记录时返回；该行为由 `server/tests/test_business_response_headers.py` 固定。
  - **非安全方法**（`POST`、`PATCH`、`PUT`、`DELETE` 等可能已产生副作用）：保留 handler 的原始状态码、响应体和既有响应头（含 `WWW-Authenticate` 等），并追加固定响应头 `X-Business-Audit: degraded`。该头只表示请求级审计未能持久化，不表示操作成功或失败，客户端不得仅因该头重试已完成的写操作，应按原状态码与响应体处理；运维通过固定脱敏日志 `business request audit could not be persisted (method=..., status=...)` 观察，不记录路径、用户标识、请求数据或原始审计异常。handler 返回的失败状态同样保留（例如 409 不被替换为 503）。
  - 该请求级审计**不是**保护域事务的审计：登录/会话、用户与角色写入、导出、图谱修订/更正、来源策略等在各自事务内写审计并 fail closed（失败回滚并返回各自的固定错误，例如登录审计失败返回 503 `business audit record could not be persisted` 且不建立会话）。中间件不得用通用 503 覆盖这些已提交或已回滚的响应。
  - `X-Business-Audit: degraded` 是保留响应头，只在非安全方法且请求级审计失败时出现；正常审计响应不带该头。该契约不改变鉴权、授权、业务响应形状或既有安全响应头。
  - **可选只读采样**：默认 `BUSINESS_AUDIT_READ_SAMPLE_RATE=1.0`，即完整审计。仅当运维显式调低采样率时，且请求是已认证、成功（<400）、安全方法且路径精确命中非敏感元数据白名单（当前只有静态文档格式能力 `GET /api/v1/documents/formats`，响应不含用户、文档或凭据材料）才可能跳过请求级审计。写操作、失败读取、登录/会话、事务内审计以及白名单外的一切读取永不采样；设置读取失败时回退为完整审计。采样只影响请求级审计，不改变追加式哈希链、`X-Business-Audit` 契约或业务响应。
- **安全响应头**：`BusinessAPIResponseHeadersMiddleware` 对 `/api/v1`（含导出下载、页面 PNG 图片、正常与 4xx/5xx 响应）及 `/healthcheck`、`/readyz` 的每个响应统一确保 `Cache-Control: no-store`（保留已有更强值如 `private, no-store` 并补足 `no-store`）、`X-Content-Type-Options: nosniff`、`Referrer-Policy: no-referrer`、`X-Frame-Options: DENY`，每项恰好一份；未处理异常也返回带这些安全头的固定 500 响应而不泄漏异常文本。不添加可能破坏前端资源的限制性 CSP 或纯 HTTP 下的 HSTS。worker 自身的健康端点返回相同安全头。web 代理隐藏 API 的同名副本并统一由 `frontend/security-headers.conf` 发送一套安全头，避免经代理后出现重复。
- OpenAPI 在五条路由声明 401 响应和 `WWW-Authenticate` Bearer 响应头，取消与队列深度路由声明 403，单项、事件和取消声明 404，列表与队列深度不声明 404。401、403、404 共用 `ErrorResponse` 模型 `{"detail": str}`，声明只描述现有实际错误响应，不改变鉴权、返回字段或事件。
- **请求体与 JSON 字段上限**：`business_app.py` 对 `/api/v1` 的请求体按应用实际读取的字节执行 16 MiB（16,777,216 字节）上限，不依赖声明的媒体类型：`application/json`、`application/*+json`、未声明 Content-Type 以及其他类型（含 multipart/form-data）都经过该门禁，缺失、谎报或不可信 Content-Length 都不能绕过。中间件不预先缓冲整个请求体，只包装 ASGI `receive` 并累计应用真正读取的字节，因此从不读取请求体的处理器（包括普通读接口）不受影响。唯一例外是文档登记路由 `POST /api/v1/documents` 且媒体类型为 `multipart/form-data` 时使用与 web 代理对齐的 513 MiB（537,919,488 字节）整请求上限；该路由仍按 512 MiB 单文件上限流式暂存。带尾斜杠的 `/api/v1/documents/` 不是登记路由（路由器会重定向），其他方法与媒体类型也不享受该例外。超限返回固定 413 `{"detail": "request body too large"}`，非法 Content-Length 返回固定 400 `{"detail": "invalid content length"}`。400/413 与业务响应一样带相同安全响应头，且在鉴权前判定，因此超限请求不区分凭据；正常大小请求的 401/403 顺序不变。
- **DTO 单项与聚合上限**：覆盖目标每项 2,000 字符（30 项、总计 64 KiB UTF-8）；审核 `chosen`/`rejected` 各 50,000 字符；导出过滤项每项 500 字符、每个列表 1 MiB，`task_id` 200 字符；场景 `objectives`/`constraints` 每项 2,000 字符（各 100 项、64 KiB）；`forces`/`stages` 各 100 项（每项 256 KiB JSON，总计各 1 MiB），`forces` 内嵌单位合计最多 1,000 项（上述请求边界先于领域校验执行）；任意场景 JSON map（`initial_situation`、`parameters`、`units`、`source`、`input_parameters`、`overrides`）256 KiB、10 层嵌套、20,000 个 JSON 值；评分 rubric 64 KiB、6 层。字节按紧凑 JSON 的 UTF-8 长度（`ensure_ascii=False`）计算。限额只作用于请求模型：持久化读取、场景实例化和旧生成作业载荷仍使用宽松模型，已存模板、快照与样本保持可读；超限字段返回 422 `HTTPValidationError`，其中限额错误只保留 `type`/`loc`/`msg` 等有界元数据，不回显字段值或整个请求体，其他校验错误保持 FastAPI 默认形状。
- **版本演进**：接口使用 `/api/v1` 前缀。公开字段名、类型、可空性、状态枚举值、事件类型字符串和取消/终态语义构成当前 v1 契约，现有客户端（`frontend/src/api.js` 的 `jobsApi`）和回归测试依赖这些字段与形状。新增可选响应字段属于增量变更；任务列表 `offset`、事件 `before_event_id` 和分页响应头同样属于向后兼容的增量扩展，响应体仍为原数组，旧客户端可忽略新增查询参数/响应头。删除或重命名字段、改变 `status`/`event_type`/`stage` 语义或改变终态/取消行为会破坏兼容，需要新 API 版本或同步更新模型、OpenAPI、契约测试和客户端。当前没有独立弃用流程或跨版本协商机制，`stage` 是自由字符串，客户端应按未知值回退处理。`result` 在 OpenAPI 中是普通对象，但 `dataset_generation` 的失败诊断字段、停止原因和覆盖结构已被前端与回归依赖，变更需同步客户端、OpenAPI/模型和测试。可选请求字段 `coverage_iteration` 同样是增量变更：省略时不进入请求身份，旧哈希与幂等重放保持兼容；旧结果缺少迭代字段时按默认值读取。`relation_type_coverage`/`source_coverage` 为可选增量字段，旧结果缺省为空列表。

### 4.7 样本退回重生成（第一、二层后端，DRAFT）

`POST /api/v1/samples/{sample_id}/return` 不是 jobs 契约，而是审核状态机向后续重生成栈交接的锚点。它是本层唯一的退回入口，普通拒绝仍走 `PATCH /api/v1/samples/{sample_id}/review` 且行为不变。

- **权限与可见性**：仅 `reviewer`、`data_admin`、`system_admin`；`data_preparer`、`read_only` 及其他角色固定 403。样本不存在 404；复用详情读取的图谱/语料/来源/场景/修订依赖守卫，越范围或不可核验来源按既有 403 拒绝，不泄漏退回状态。
- **前置条件**：样本必须为 `needs_review`，且带当前 `stage_sources_version`/`stage_sources`、通过现有阶段来源与场景绑定校验、属于同一任务精确样本集合的已持久化生成结果。旧样本缺少完整身份或结果锚点时固定 409，不从遗留记录推断根来源。
- **强修订**：`GET /api/v1/samples/{sample_id}` 返回强 `ETag`（存储 payload 与 `updated_at` 的摘要）；退回必须带单一强 `If-Match`。缺失 428，弱标签/`*`/多值/格式错误 400，与当前行不一致 409。退回在同一写事务内重读并再次比对。
- **写入与回执**：事务只改样本公开状态为既有 `rejected`；同事务插入不可变 `dataset_sample_returns`（父/根样本、原任务、生成作业/请求哈希/结果摘要或前序血统、前/后修订、输入清单及摘要、私有原因、操作者、时间）并写脱敏审计（不含原因）。`Idempotency-Key` 相同且请求摘要相同时重放同一回执，同键不同请求 409，已退回的父样本再次退回 409。审计失败整体回滚。
- **封闭与后续**：退回后的父样本在 `DatasetSampleRepository.update_review` 的共享 CAS 内、以及审核/评分路由的早期检查中都被拒绝；评分在创建 provider 之前即返回 409。`dataset_sample_return_children` 以 `return_id` 唯一约束保证后续专用任务至多提交一个确定性子样本。
- **第二层：有界重生成队列**：`POST /api/v1/samples/{sample_id}/regenerate` 仅允许 `data_admin`/`data_preparer`/`system_admin`（与生成入队一致，worker 执行角色同源），可选 `Idempotency-Key`，返回 202 `JobResponse` 并复用现有 `GET /api/v1/jobs/{job_id}` 轮询。样本不存在 404；未退回固定 409；复用详情读取的图谱/语料/来源/场景守卫，越权或来源不可核验按既有 403 或固定 409 拒绝。已存在子样本时重放同一作业，不再创建新作业。
- **冻结输入与复核**：父样本必须仍是退回事务提交的精确 `rejected` 行（当前强修订等于退回记录 `post_revision`），并重建完整输入清单与存储的规范 JSON/摘要逐字节比对：父样本 payload（状态归一为退回前）、原任务/场景快照绑定、原生成作业/请求哈希/结果摘要、根/原任务/前序血统。模板文本取自 `answer_template_snapshot`/`think_template_snapshot`，模型、提示版本与参数取自分阶段 provenance 并重新计算版本摘要；证据按 `stage_sources` 的有序来源键从父样本不变证据中恢复并复核摘要，不查询图谱、不新增来源。来源文档、修订依赖与导出策略在任何 provider 调用前和最终事务内都重新校验。
- **任务与作业准入**：专用任务 ID 与唯一标记由退回 ID 确定性派生，在队列 `BEGIN IMMEDIATE` 写事务的现有钩子内插入；全局/账号活动配额、`resource_key` 串行化与幂等键都在同一事务内判定，失败整体回滚，不留孤儿任务或作业。一个退回至多一个作业。
- **worker 与持久化**：worker 在构造模型/图客户端前重新授权持久化账号并复核同一清单；只调用父样本持久化模板/模型/参数生成 think（如启用）与 answer。最终在 `BEGIN IMMEDIATE` 事务内复核清单、来源、任务所有权、作业租约与取消围栏，然后插入确定性子样本、`dataset_sample_return_children` 绑定、作业结果与脱敏审计。子样本保留问题、证据、覆盖单元、指令、场景上下文、场景绑定与来源身份，写入 `sample_return_lineage` 元数据；不继承旧评分/候选/偏好。相同确定性子内容的重试为空操作，不同内容失败封闭。父样本保持 `rejected`，不重新可审、不改原结果。
- **剩余边界**：OpenUI、批量退回与运维重试界面仍未实现；子样本可再次退回（前序血统），但跨层批量/运维流程尚未覆盖。

## 5. 文档删除意向登记契约（当前，仅待审核）

`GET` 与 `POST /api/v1/documents/{document_id}/deletion-request` 使用共享业务数据库中的当前文档行。GET 要求已认证且通过文档范围授权，返回状态、页/结构块/片段计数及待审核请求是否匹配当前来源；来源摘要仅向管理员显示。POST 仅允许 `data_admin`/`system_admin`，要求 64 位小写 SHA-256 来源摘要和 trim 后 1–2000 字符原因。首次请求返回 201，同账号、同摘要和同原因重试返回原回执；来源陈旧或请求冲突返回固定 409，输入错误返回不回显内容的固定 422。不存在或不可见返回 404。

POST 在一个 `BEGIN IMMEDIATE` 事务中重读并验证持久文档身份、来源快照和范围授权，然后插入唯一待审核请求并写审计；任何一步失败整体回滚。GET 只读并在同一快照内读取文档与请求。接口不删除原文件、页面、抽取文本、图谱、样本或导出，也不启动 worker；审核、批准执行、保留期限、图谱退役和处理副本删除仍未实现。回归见 [test_business_source_deletion.py](../server/tests/test_business_source_deletion.py) 与 [document-deletion-request.test.js](../frontend/tests/document-deletion-request.test.js)。

## 5.1 统一来源/使用与删除状态披露契约（当前）

`GET /api/v1/governance/status` 需要有效 bearer 认证，支持 `resource_type`（`document`/`scenario`/`graph_scope`/`export`）、`corpus_id`、`graph_scope`、`limit`（1–500，默认 100）和 `offset` 查询；请求越权语料或图谱范围返回 403，参数越界或非法资源类型返回 422。结果在授权集合内确定性排序并分页，`total` 为过滤后的总数；文档遵循语料/图谱范围，场景模板沿用既有角色/审核状态可见性且无范围字段时仅在未指定语料/图谱过滤时出现，场景快照遵循图谱范围，导出要求 manifest 内全部语料与图谱范围均获授权。

返回项包含 `resource_type`、`resource_id`（场景带 `scenario_kind`/版本与模板关系）、`corpus_ids`/`graph_scopes`、安全的来源/使用声明（文档声明、场景 `source`/`source_reference`、图谱范围与导出的授权来源文档声明、导出来源文档版本与场景快照版本/哈希）以及 `deletion`：文档返回 `none` 或 `pending_review`（仅请求 ID/时间、`source_matches_current`、`downstream_impact=unassessed`，不返回原因/请求人/来源摘要）；导出返回 `active`/`expired`/`revoked`、时间戳和 `payload_available`；场景与图谱范围明确返回 `not_tracked`。响应不包含原因、操作者、存储路径、文件内容/页面/分块、凭据或内部租约/错误信息。场景 `source` 只投影白名单 `url`/`license`/`usage_note`/`source_reference` 字符串字段，导出来源文档版本和场景快照哈希只保留显式安全字段并丢弃未知/嵌套键。旧库缺失来源策略或删除请求表时按默认值只读返回，不建表。该接口只披露状态，不执行删除、保留期限或图谱退役；删除意向仍只登记待审核，见本文第 5 节与决策记录 0.10。

## 6. 验证与仍缺边界

- [test_business_module_contracts.py](../server/tests/test_business_module_contracts.py) 用 AST 校验依赖方向，覆盖函数内导入、相对导入和 `server.graph_service.business.*` 完整限定名，模块目录缺失或为空时失败。测试使用真实业务 ASGI 应用和临时 SQLite 队列，验证 `/api/v1/jobs` 的事件序列、认证、角色/范围隔离、进度、取消、终态、私有 payload 与租约标记不泄漏、错误响应，以及 `/api/v1/jobs` offset 分页、`total`/`next` 响应头、隐藏任务不泄漏到总数或偏移、事件游标延续和 OpenAPI v1 字段、参数、响应头、约束、枚举集合及 401/403/404 `ErrorResponse` 声明。
- [test_business_jobs.py](../server/tests/test_business_jobs.py) 覆盖队列持久化、事件窗口与游标延续、任务总数/偏移稳定分页、损坏行排除、筛选、迁移和并发初始化等基础行为。
- [test_business_job_admission.py](../server/tests/test_business_job_admission.py) 覆盖活动资源精确重放与冲突、全局/账号配额在多连接下的原子性、旧活动行非破坏迁移、规范行终态后存活重复行的精确重放/冲突、显式幂等键主键与有界别名绑定及终态重放、历史页码顺序哈希兼容、队列深度聚合与运维信号（最老可领取等待时长边界、过期租约边界、未对账终态计数排除已对账历史并包含损坏行、部分索引）及拒绝时无钩子/事件副作用。
- [test_business_document_queue_admission.py](../server/tests/test_business_document_queue_admission.py) 使用真实 ASGI 业务 API 与临时 SQLite 覆盖入图和页增强的相同请求重放、选项/provider 冲突、互不相交页批次、重叠守卫、旧带键页请求跨页码排序的授权重放与 provider/选项变化拒绝、409/429/503 固定脱敏映射及队列深度运维权限。
- [test_business_model_admission.py](../server/tests/test_business_model_admission.py) 覆盖同步模型调用台账的全局/账号并发、滚动窗口、幂等重放与冲突、运行中拒绝、失败重试、重启后过期租约回收、丢失租约的旧响应不能完成、调用方事务回滚、行数上限与不持久化请求内容；[test_business_documents_api.py](../server/tests/test_business_documents_api.py) 与 [test_business_generation_api.py](../server/tests/test_business_generation_api.py) 以合成 enricher/teacher 模型覆盖两个同步端点的 429 固定脱敏拒绝、`Retry-After`、幂等重放、键冲突、陈旧重放与部分写入不产生重放。
- [test_business_ingest_cancellation.py](../server/tests/test_business_ingest_cancellation.py) 覆盖取消/失败对账的同 job 租约切换、重复取消、来源变更、后续 job、已完成/失败/越范围文档保护及旧负载缺快照兼容。
- [test_business_worker.py](../server/tests/test_business_worker.py) 与 [test_business_generation_api.py](../server/tests/test_business_generation_api.py) 覆盖生成作业 `succeeded`/业务结果 `failed` 的三个停止原因、取消优先于空结果诊断、覆盖与空白候选标签、无样本写入/不送审，以及 worker 取消与终态对账。
- [test_business_provenance.py](../server/tests/test_business_provenance.py) 覆盖来源声明元数据/持久化证据校验及旧 episode 与旧证据的历史兼容。
- [test_business_evidence_packages.py](../server/tests/test_business_evidence_packages.py) 覆盖 `evidence-package.v1` 不可变证据包生成落库、SQLite 禁止更新/删除、重开数据库哈希校验加载、规范 payload/未知版本/篡改拒绝、场景快照/任务/证据漂移拒绝、生成写事务回滚、样本读取/审核/导出对篡改或缺失包的阻断及导出追溯字段。
- [test_business_ingest_failure_diagnostics.py](../server/tests/test_business_ingest_failure_diagnostics.py) 以合成模型与图客户端双件覆盖确定性校验失败不重试、临时模型失败有界重试后成功、来源冲突确定性失败、固定脱敏诊断目录/阶段映射及不泄漏原始响应/正文/章节/URL/凭据；[ingestion-diagnostics.test.js](../frontend/tests/ingestion-diagnostics.test.js) 覆盖前端解析、安全标识过滤、复制文本与文档行/重试进度展示。
- [test_business_sample_returns.py](../server/tests/test_business_sample_returns.py) 以真实登录态 ASGI 应用和临时 SQLite 覆盖退回的角色/范围/来源守卫、详情强修订与过期、状态流动、同键重放与冲突、私有原因与审计、审计失败回滚、多连接写入封闭、返回后评分不创建 provider、并发审核/退回串行化、旧样本拒绝及原生成请求重放。
- [test_business_governance_status.py](../server/tests/test_business_governance_status.py) 以真实登录态 ASGI 应用和临时 SQLite 覆盖治理状态接口的 401、角色/语料/图谱隔离、场景模板/快照可见性、来源/使用声明投影、文档待审核删除与来源匹配、导出 active/expired/revoked/归档状态、过滤/分页、敏感字段排除及旧库只读不建表。
- [test_business_sample_regeneration.py](../server/tests/test_business_sample_regeneration.py) 以真实登录态 ASGI 应用、真实 worker 和临时 SQLite 覆盖退回样本的有界重生成：单一确定性子样本且父样本/原结果不变、同键与无键重放、并发不同操作者冲突、父样本/来源/文档变化拒绝、角色与范围拒绝、配额与准入失败不留任务、取消、失败重试后仅一个子样本、worker 重新授权、provider 调用前复核及子样本再次退回的链式血统。
- 仍缺：私有表访问禁令的全面实施、worker 的文档入图 work 与 `documents_router` 解耦（页增强 work 已移出）、`source_policy`/`documents_router` 混合职责拆分、跨模块事务统一边界或 outbox/saga（取消/失败对账仍是 `domain_reconciled` 补偿）、FR-12 全部阶段的可恢复队列化、jobs 之外的模块 API/事件契约测试，以及多副本队列与生产恢复演练。上述未完成项不因本文或回归通过而视为已验收。
