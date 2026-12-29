# 阶段 0 业务与技术决策记录（0.2–0.14）

本记录汇总当前工作区可核对的做法与待决事项，对应 [阶段 TODO](business_implementation_todo.md) 的 0.2–0.14。依据包括 [需求规格](llm_training_data_preparation_requirements.md)、[部署基线](business_deployment.md)、现有代码与 Compose，以及 [文档与图谱验证记录](document_graph_validation.md)。

除明确引用的实际记录外，以下内容均未完成正式业务评审或批准，不代表阶段 0 或需求验收通过。测量统计、测试计数与验证边界统一以 [文档与图谱验证记录](document_graph_validation.md) 为准，本文不重复易过期的临时计数。

## 0.2 部署形态、浏览器、环境、身份与隔离

**状态**：业务应用为 B/S 模块化单体加独立 worker。FastAPI 在 `business_app.py` 提供 `/api/v1`，React 静态页由 nginx 提供，worker 消费 SQLite 队列。生产 Compose 包含 `web`、`business-api`、`business-worker` 和 `neo4j`，开发、测试与生产配置分离。`web`、API、worker 使用非 root 镜像并启用只读根文件系统；Neo4j 不在只读根范围内，也未发布宿主机端口。旧 `server/` 参考 REST 与 `mcp_server/` 不属于业务部署。

**身份与范围**：用户名密码登录，密码用 scrypt 哈希。随机 bearer 会话只保存 SHA-256 摘要，可撤销，TTL 默认 43200 秒，可配置为 60–604800 秒。角色为 `data_admin`、`data_preparer`、`reviewer`、`read_only`、`system_admin`。用户、角色与范围存 SQLite 并按请求读取；`data_admin` 和 `system_admin` 可跨语料与图谱范围，其余角色仅访问显式分配的 `corpus_ids`/`graph_scopes`，未分配即无权限。

**边界**：模块共享同一 SQLite 仓储，尚未强制模块私有表与依赖契约（TODO 1.16、1.17）。无正式浏览器与版本兼容矩阵；已记录的只读浏览器核验为 `1ef441c` 图谱页桌面与移动视口，仅覆盖该快照的图谱查询、证据按需展示和纠错确认前流程，未覆盖其后的 UI 改动、完整登录/角色流程、辅助技术或真实设备，范围与边界见 [业务工作台界面设计指引](business_ui.md) 和 [文档与图谱验证记录](document_graph_validation.md) 的只读浏览器核验主题记录。无企业 SSO/MFA，单节点无高可用。

**待确认**：产品与架构负责人确认浏览器范围、环境分层及是否接入统一身份源。安全负责人确认 MFA 与会话策略。架构负责人确认模块契约与是否拆分服务。

**核对**：[business_app.py](../server/graph_service/business_app.py)、[auth.py](../server/graph_service/business/auth.py)、[identity.py](../server/graph_service/business/identity.py)、[docker-compose.business.yml](../docker-compose.business.yml)、[test_business_auth.py](../server/tests/test_business_auth.py)、[test_business_auth_scope_regression.py](../server/tests/test_business_auth_scope_regression.py)、[验证记录](document_graph_validation.md)。

## 0.3 存储、文件/对象、队列与密钥

**状态**：元数据、队列、审计哈希链与导出 BLOB 存于 SQLite `business.db`。原始文档存本地 `/data/documents` 持久卷，图谱存 Neo4j 5.26 Community 卷。队列为单写 SQLite 状态机（queued/running/retry_wait/succeeded/failed/cancelled），支持幂等键（≤200，按 `job_type` 与 payload 哈希绑定）、`resource_key` 活动互斥（生成按 `task_id`，文档入图按文档，页增强按文档与规范化页码集合）、原子认领、按 actor_subject 轮转的公平认领（账号内保持 created_at/job_id FIFO）、租约续期与过期回收、陈旧围栏和取消，默认 `max_attempts=3`。worker 并发 1–16，默认 4；页级并发 1–4，默认 2。429/5xx 可重试，遵循 `Retry-After` 或线性退避，上限 60 秒。

**启动与迁移**：各模块在 SQLite 本地事务中初始化或迁移 schema，例如 `BusinessRepository.initialize()` 和 `SQLiteJobQueue._initialize()` 使用 `BEGIN IMMEDIATE`。队列与身份存储启用 WAL、`busy_timeout` 和锁冲突重试。`test_business_concurrent_startup.py` 覆盖单节点 API 与 worker 并发冷启动及旧库迁移；这是单节点回归，不是多副本并发迁移或生产恢复/容灾演练。这些仍是模块内的局部事务和局部迁移：仓储、队列、身份、文档、来源策略各自建表或升级，尚无覆盖全部模块的统一迁移协调器、全局迁移锁或跨模块版本编排。Compose 启动顺序是编排措施，不是唯一保护，也不能据此认定多副本或任意并发迁移已安全。

**入图固定与失败对账**：`document_ingest` 入队固定 `source_snapshot_sha256` 及嵌入/抽取配置；最终 `failed`（含最终租约过期）只对账仍由该任务占用的 `processing` 文档，标记 `failed`、保留来源并允许重提，不做自动重试。旧负载缺少该字段保持未固定兼容，显式空、非法摘要或来源变更使旧任务失败而非改写当前文档。

**队列准入、活动资源与配额**：`document_ingest` 的活动资源身份为 `document-ingest:<document_id>`，`page_enrichment` 为 `page-enrichment:<document_id>:<规范化页码集合摘要>`（空集合表示“所有仍待增强页面”）。完全相同的幂等键或活动资源请求返回原任务，不新增事件；同一活动资源但选项、来源快照、嵌入/抽取配置或 provider 目标/模型不同时，在入队前返回固定脱敏 409，不写任务、不运行入队钩子。页增强请求先排序去重；前端按每批最多 500 页顺序提交的互不相交批次保持可用，与同文档活动任务页码相交（含空集合与显式页码相交、旧任务页码无法解析）时返回固定 409，互不相交批次继续入队。

显式幂等键先在主键列查找，再查持久别名。活动资源重放携带新的显式键时，未绑定任务把它绑定为主键；已绑定任务在同一写事务内登记别名（每任务最多 8 个，已接受键永不驱逐）。任何返回过成功的键在任务终态后仍可重放；别名达到上限或键已属于其他请求时返回固定 409，不新增任务或事件，原客户端键的契约不变。页增强旧请求哈希按客户端页码顺序计算，升级后页码才排序去重；幂等键命中但完整哈希不同时，仅当文档、图谱/语料范围、provider 目标与模型规范化一致且页码集合相同，才用持久载荷中的历史页码顺序重算历史哈希并比对。匹配则重放，否则保持 409；新请求仍按排序后的哈希精确重放，历史载荷与哈希不被改写。

升级迁移为旧的活动 `document_ingest`/`page_enrichment` 行补写资源身份：每个自然身份由最早的既有行保留，其他活动重复行获得确定性 `legacy-duplicate` 资源键，并在 `resource_identity` 另记其自然身份；不覆盖既有 `resource_key`，也不改写状态、租约、结果或错误，malformed 载荷保持原样。迁移在 `BEGIN IMMEDIATE` 内完成，按 rowid 分批读取，不一次加载无界历史。入队在同一个 SQLite 写事务中先按精确 `resource_key` 查活动任务，未命中时再按 `resource_identity` 精确解析仍存活的历史重复行，不使用前缀或 `LIKE` 通配：完整请求哈希一致才重放原任务，否则返回固定脱敏 409。因此规范行先转终态也不会允许同一身份的新任务，直到存活重复行也结束。`dataset_generation` 的 v1 迁移语义保持不变，#108 provider 旧哈希兼容和 #118 生成所有权/载荷身份也不变。文档任务的身份包含文档来源快照摘要、嵌入配置摘要与抽取配置版本/摘要，因此重试必须与首次入队一致，配置漂移按 409 处理。

全局活动积压与每账号活动工作在同一入队写事务内、在精确幂等/活动资源重放查询之后、在入队钩子/插入/事件之前原子检查。默认全局上限 200，每账号上限 50（`BUSINESS_JOB_ACTIVE_LIMIT`、`BUSINESS_JOB_ACTOR_ACTIVE_LIMIT`，均为 ≥1）。默认值用于限制 SQLite 与内存增长：200 为最大 worker 并发 16 的 12.5 倍，允许突发但保持有界；50 允许单个用户提交 50 个 500 页批次（25,000 页），又不会独占默认积压的 1/4 以上。新任务以已认证的稳定账号标识（`BusinessPrincipal.subject`）记入独立 `actor_subject` 列并据此计配额；旧行或内部入队没有可信账号时为 NULL，只计入全局积压，不归属任何用户。

**领取后重新授权**：入队时在持久载荷中另存服务器签发的稳定账号 ID `actor_user_id`，但不把它加入请求身份（`request_identity_payload`），因此幂等键、活动资源重放和历史请求哈希不变；`actor`/`actor_subject` 的审计与配额归属也不变。worker 对每次认领和重试在构造模型/图客户端或产生领域副作用前，按该 ID 重新读取当前账号、`is_active`、角色、图谱范围与语料范围，不看可变用户名。非管理员的有效语料范围为“排队范围 ∩ 当前分配”：排队为全范围而账号已降级时收窄为当前分配，排队为显式范围而账号仍为管理员时保持显式范围，绝不扩大。账号停用/删除、角色撤销、图谱范围撤销或有效语料为空时，任务在同一队列事务中转为终态 `cancelled`，错误为固定脱敏文案，事件为 `authorization_revoked` 且 `detail.reason` 仅为固定机器码（不含用户名、范围值或载荷）；历史 payload、结果和更早事件保持可读。缺失 `actor_user_id` 的旧活动任务在已配置身份存储的 worker 中按“无可信账号”取消并要求重新提交，不按 `actor` 用户名猜测归属；未配置身份存储的隔离合成测试夹具保持原有执行语义。重放的既有任务始终按其原持久 actor 授权，重放调用者的当前权限不会被静默继承。

超限返回固定脱敏错误：全局积压 503 `job queue is at capacity; retry later`，账号配额 429 `active job limit reached for this account; retry later`，均不含其他用户、任务或范围信息。授权运维角色（`system_admin`、`data_admin`）可通过 `GET /api/v1/jobs/queue-depth` 查看聚合的 queued/running/retry_wait/active 数、调用者自己的活动数及配置上限；不提供按用户或范围拆分。该队列准入不改变历史任务的无界分页读回，也不在入队响应 DTO 中增加字段（#135 另行处理 `updated_at`）；同步文档登记/解析、直接单页增强与教师评分另由下述同步模型调用准入限制，导出流程不变。

**同步模型调用准入**：直接单页增强（`POST /api/v1/documents/{document_id}/pages/{page_number}/enrich`）与教师评分（`POST /api/v1/samples/{sample_id}/score`）仍在 API 请求内同步执行，但每次模型调用先在 `business.db` 的 `business_model_call_admissions` 台账中预留一个带租约的槽位。默认全局最多 4 个并发、每账号最多 1 个并发，并有每账号 15 分钟 30 次的滚动窗口（`BUSINESS_MODEL_CALL_CONCURRENCY`、`BUSINESS_MODEL_CALL_ACTOR_CONCURRENCY`、`BUSINESS_MODEL_CALL_ACTOR_WINDOW_LIMIT`、`BUSINESS_MODEL_CALL_ACTOR_WINDOW_SECONDS`）。超限立即返回固定脱敏错误并带 `Retry-After`，不排队等待：全局容量 503 `model call capacity is at capacity; retry later`，账号并发 429 `active model call limit reached for this account; retry later`，账号窗口 429 `model call rate limit reached for this account; retry later`；错误不含其他用户、端点或凭据。可选的 `Idempotency-Key`（≤200）绑定账号、操作、资源与规范化完整请求哈希（含模型、provider 配置指纹和相关不可变输入）：已成功完成的相同请求重放已记录结果摘要，路由重读当前持久资源并核对摘要后才返回原响应形状，摘要不匹配返回固定 409 `the resource changed after the original request; use a new idempotency key`；同一键用于不同请求返回固定 409 `idempotency key is already bound to a different request`；相同请求仍在运行时返回固定 409 `an identical request is already in progress; retry later` 而不等待。失败、取消或回滚的请求释放该键以便重试；每次实际发起（包括失败后用同一幂等键重试）都计入滚动窗口，成功重放与运行中冲突不计费。运行中的调用在本地模型工作未结束时按租约续期，续期有界；进程崩溃或重启后不再续期，运行行由后续准入标记过期，重启后不会重放未完成工作，也不会永久阻塞；丢失租约的旧响应不能完成、写入结果或重放新租约。台账只按滚动窗口与回执保留期分批清理，绝不为满足行数上限而静默删除仍在窗口内的配额记录或可重放回执；台账饱和时返回固定脱敏的容量错误与 `Retry-After`，而不是丢失上述保证。教师评分的结果回执、租约校验与样本写入、审计在同一 SQLite 事务中提交；文档存储与台账共享同一数据库时，页面写入、租约校验与回执也在同一事务中提交。台账只保存账号、操作、资源引用、请求哈希与结果摘要，不保存请求内容、模型输出、端点或凭据。该准入不替代 provider 侧配额。

**密钥**：凭据由 Compose 环境变量注入。开发环境读取 `.llm_config`，部署使用未入库的密钥文件。配置字段对模型、嵌入、Neo4j 密码和引导密码使用 `exclude=True`/`repr=False`（引导密码为 `SecretStr`），设置序列化与导出 manifest 不包含这些凭据。现有任务载荷/快照回归覆盖生成、页面增强与入图任务，不写入凭据。worker 对透传异常和部分日志做凭据脱敏，现有回归覆盖这些序列化、任务载荷/快照、导出 manifest、部分 worker 日志/公开错误与页面增强错误，但不是对所有日志路径的全面保证。队列页增强、单轮生成与文档入图任务在入队时绑定生效的非敏感 provider 配置：有效 base URL（仅接受含合法 1–65535 端口的绝对 HTTP/HTTPS 端点，拒绝 userinfo、query/fragment、反斜杠、内部空白与控制字符、畸形 DNS 标签/端口、带作用域 IPv6 及非法 IPv4/IPv6 字面量；保留显式 scheme、路径与端口，仅规范化 scheme、主机名（ASCII 小写与 IDNA 规范化）、首尾空格与末尾斜杠；未配置时解析为 `https://api.openai.com/v1`）、模型 ID 与 SHA-256 配置指纹，不记录密钥或其哈希。路由在入队前把非法当前 provider 配置映射为固定脱敏 503，保持鉴权/范围与有效或非法 `Idempotency-Key` 语义且不写队列。队列为页增强/生成任务另存等价于升级前原始有效载荷的内部请求身份，仅用于幂等键与活动资源重放校验，持久载荷仍保存规范化绑定与指纹，且不改变其他任务类型的请求哈希；请求字段、provider 目标或模型变化仍按冲突拒绝。worker 在构造任何模型或图客户端前校验队列载荷与当前设置：新载荷须记录字段、指纹及当前配置一致；无指纹的旧载荷仅在显式记录 `base_url` 键（`null` 解析为默认端点）、有效 `model_id` 且与当前设置规范化后完全一致时兼容，缺失、格式错误、非法当前/旧 provider 配置或其他不一致均视为不可验证；文档入图队列载荷没有绑定字段时无法证明原配置，一律不可验证并在构造模型/图客户端前失败终止，不用当前设置推断原配置；只有持久载荷记录 `base_url`/`model_id` 的历史任务按上述旧载荷规则校验匹配后兼容执行。幂等/活动资源重放的旧格式文档入图请求不依据当前设置推断原配置：只有持久载荷明确记录 `base_url` 与 `model_id`（若记录配置指纹还须校验一致）、重算的规范化 provider 指纹与当前请求一致，且重算的历史请求哈希与持久 `request_hash` 一致时才重放；完全未记录 provider 字段的历史任务（包括已完成任务）无法证明原配置，一律返回 409。端点或模型漂移及不可验证状态使任务立即以固定、可操作、脱敏原因失败（要求重新入队，不做传输重试），不会把当前凭据发往旧或未知端点；同一有效目标与模型的密钥轮换仍允许并注入当前凭据，已核对端点用于实际调用。错误与日志不包含端点或凭据。回归见 [test_business_provider_config_binding.py](../server/tests/test_business_provider_config_binding.py)。

**网络与同步边界**：生产 Compose 中 `application` 和 `provider_egress` 是普通桥接网络，`graph` 为内部网络。API 加入 `application` 与 `graph`，在默认 Docker 桥接配置下具备出站能力；API 在检索查询向量、直接单页增强 API 和教师评分时会调用外部模型。前端加入 `application`，worker 加入 `provider_egress` 与 `graph`，Neo4j 只加入内部 `graph`。Compose 未按目的地址限制出站，放宽或收紧需由部署环境的防火墙、代理或网络策略配置。文档登记/解析、直接单页增强 API（`pages/{page_number}/enrich`）、教师评分与导出在 API 请求内同步执行；UI 选择一页或多页后提交的批量页增强任务（`page-enrichment-jobs`）、文档入图和单轮生成由 worker 异步处理。

**其他限制**：仅单节点 SQLite 与本地卷，无对象存储、分布式队列、正式密钥管理/轮换与备份恢复演练。导出归档存 SQLite BLOB，7 天到期清理（启动时与每小时），大导出体积未评估。

**待确认**：架构与安全运维负责人决定是否迁移关系库、对象存储、多副本队列与正式密钥管理，明确同步/异步边界并安排恢复演练验收。部署环境负责人确定 API 与 worker 的模型出站范围和代理策略。

**核对**：[provider_config.py](../server/graph_service/business/provider_config.py)、[jobs.py](../server/graph_service/business/jobs.py)、[model_admission.py](../server/graph_service/business/model_admission.py)、[worker.py](../server/graph_service/business/worker.py)、[repository.py](../server/graph_service/business/repository.py)、[identity.py](../server/graph_service/business/identity.py)、[docker-compose.business.yml](../docker-compose.business.yml)、[business_deployment.md](business_deployment.md)、[test_business_jobs.py](../server/tests/test_business_jobs.py)、[test_business_model_admission.py](../server/tests/test_business_model_admission.py)、[test_business_worker.py](../server/tests/test_business_worker.py)、[test_business_worker_retry_arbitration.py](../server/tests/test_business_worker_retry_arbitration.py)、[test_business_ingest_source_snapshot.py](../server/tests/test_business_ingest_source_snapshot.py)、[test_business_ingest_terminal_recovery.py](../server/tests/test_business_ingest_terminal_recovery.py)、[test_business_concurrent_startup.py](../server/tests/test_business_concurrent_startup.py)、[test_business_credential_security.py](../server/tests/test_business_credential_security.py)、[test_business_provider_config_binding.py](../server/tests/test_business_provider_config_binding.py)、[test_business_export_lifecycle.py](../server/tests/test_business_export_lifecycle.py)、[验证记录](document_graph_validation.md)。

## 0.4 语料库映射、跨图谱授权与删除策略

**状态**：登记文档显式绑定 `corpus_id` 与 `group_id`，同一语料和图谱范围按 SHA-256 去重，唯一约束为 `(corpus_id, group_id, file_sha256)`；相同来源字节可在不同图谱范围独立登记，同一授权范围内的重复登记返回该范围内既有文档的 409 冲突。文档声明字段随 manifest、chunk、episode metadata、检索与导出保留。检索、生成与导出按语料和图谱范围授权过滤。场景快照固定 `graph_scope`，任务范围必须与快照一致。旧记录缺失声明保持空值，不回溯。

**边界**：未实现显式图谱替代或退役，也未实现旧范围重解析与图谱删除。历史向量维度不兼容（记录过 384 与当前 4096）尚无迁移或重建策略。跨图谱联合查询未实现，只有管理员可按角色跨范围访问。数据保留与删除见 0.10。

**待确认**：数据管理员与架构负责人确认语料与 `group_id` 映射规则、跨范围访问授权方式，以及图谱版次替换、删除和重嵌入策略。

**核对**：[documents_router.py](../server/graph_service/business/documents_router.py)、[document_store.py](../server/graph_service/business/document_store.py)、[documents.py](../business_core/documents.py)、[graph_router.py](../server/graph_service/business/graph_router.py)、[test_business_provenance.py](../server/tests/test_business_provenance.py)、[test_business_graph_ingestion.py](../server/tests/test_business_graph_ingestion.py)、[test_business_graph_correction_api.py](../server/tests/test_business_graph_correction_api.py)、[test_business_document_scope_uniqueness.py](../server/tests/test_business_document_scope_uniqueness.py)。

## 0.5 文档声明、范围与视觉/评估边界

**状态**：支持 PDF、DOC、DOCX、TXT、Markdown、HTML、HTM，由扩展名注册表驱动，未知格式显式拒绝，不按来源、授权或数据类型设置准入门槛。保存 title、author、source_url、authorization_note、usage_note、language 等声明，旧记录空值不回填。解析器、分块策略、OCR/视觉模型版本及页面或结构 locator 进入 chunk、episode、证据与导出。当前单文件上传代码上限为 512 MiB，不是业务确认规模。

**验证边界**：真实 PDF 初次文本层测量、两页视觉复看、非 PDF 定位核验、旧扫描书历史运行、合成金标、单查询 trace、离线分块策略对比、容器/前端记录与实现核对见 [文档与图谱验证记录](document_graph_validation.md) 的对应主题记录。`1ef441c` 的双书各 2 页端到端与双视口只读浏览器核验仅覆盖两书 2×2 页小样本（3 个分块/episode、24 实体、40 关系）及该快照的图谱页只读流程，无人工复核/批准，不覆盖后续 UI/接口改动或完整登录工作流。这些结果只支持结构或哈希自洽、局部流程观察，不构成全量 OCR、视觉增强、入图、事实准确率、语料级评测或人工复核验收。当前没有经领域人员复核的金标，不能推出语料级准确率或证据蕴含结论；多轮生成已纳入正式需求但尚未实现，综合质量评测仍属于后续阶段。

**待确认**：业务负责人确认语言、扫描件比例、单文件与总语料规模、OCR/视觉精度目标及图表和区域来源范围。数据管理员确认多格式真实原件验收样本。

**核对**：[验证记录](document_graph_validation.md)、[test_real_pdf_corpus.py](../tests/business_core/test_real_pdf_corpus.py)、[test_document_formats.py](../tests/business_core/test_document_formats.py)、[test_business_documents_api.py](../server/tests/test_business_documents_api.py)、[test_graph_evaluation.py](../tests/business_core/test_graph_evaluation.py)。

## 0.6 模型配置、预算与重试

**状态**：外部 LLM 走 OpenAI 兼容接口，用 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL_ID` 配置单模型。嵌入独立配置 `EMBEDDING_MODEL_ID`、`EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL` 和 `EMBEDDING_DIM=4096`，未配置外部嵌入时用本地 FastEmbed 并补零。业务问题、think、答案、教师评分、页面增强与 Graphiti 抽取共用该模型名，无逐阶段模型路由或独立奖励模型。生成参数只暴露 temperature，默认 0.2，范围 0–2；无 max_tokens、token 预算或强制结构化输出。问题数 1–50，覆盖目标 ≤30。

**超时与重试**：生成与教师评分使用 httpx，超时 90 秒（连接 10 秒），调用内不重试。页面增强使用 OpenAI SDK，超时 90 秒，`max_retries=2`，使用 `json_object`。异步任务由 worker 按 429/5xx 与 `Retry-After` 重试，默认最多 3 次；教师评分同步失败返回 502。发送内容由任务选定的文档、证据和场景内容决定，尚无可配置的数据范围白名单或供应商保留/区域策略。队列页增强、单轮生成与文档入图任务绑定 provider 目标、模型和配置指纹并在调用前校验；漂移或不可验证状态按 0.3 固定原因立即失败，不触发上述传输重试。

**调用出口**：配置外部模型时，API 在检索查询向量、直接单页增强 API 和教师评分时直接调用外部嵌入、LLM 或视觉模型；worker 在页增强任务（含 UI 提交的一页或多页）、文档入图和生成任务中调用外部模型。Compose 中 API 通过 `application`、worker 通过 `provider_egress` 接入非 internal 桥接网络，在默认 Docker 配置下具备出站能力，且未限制目的地址。出站放行或收紧由部署环境的防火墙、代理或网络策略决定，不能用“仅 worker 可出站”描述当前拓扑。

**待确认**：模型平台负责人与业务/合规负责人确认供应商、模型与阶段路由、结构化输出能力、超时/重试/token 预算、可发送数据范围及区域/保留政策。部署环境负责人确认 API 与 worker 的出口限制与代理/DNS 规则。

**核对**：[generation.py](../server/graph_service/business/generation.py)、[generation_router.py](../server/graph_service/business/generation_router.py)、[page_enrichment.py](../server/graph_service/business/page_enrichment.py)、[retrieval.py](../server/graph_service/business/retrieval.py)、[config.py](../server/graph_service/config.py)、[zep_graphiti.py](../server/graph_service/zep_graphiti.py)、[docker-compose.business.yml](../docker-compose.business.yml)、[business_deployment.md](business_deployment.md)。

## 0.7 OpenUI 锁定版本、接入方式与真实可达范围

**状态**：`frontend/package.json` 与 lock 锁定 `@openuidev/react-ui@0.20.6`、`@openuidev/react-lang@1.3.0`、`@radix-ui/react-dialog@1.3.4` 和 React 19.3.1。业务页复用官方 React UI 控件、样式与 Radix Dialog；未挂载的受限 Lang library 模块已删除。`@openuidev/react-ui` 的 peer 链要求 `@openuidev/react-headless`、`@openuidev/react-lang`、`zustand` 与 `zod`：lockfile 固定 `@openuidev/react-headless@0.20.6` 与 `zustand@4.5.7` 且无直接声明；`@openuidev/react-lang@1.3.0` 与 `zod@4.6.7` 保留显式固定（`zod` 同时锚定共享 override）。

**边界**：业务页面未导入或挂载 `react-lang` Renderer，业务 API 也未返回 OpenUI Lang 响应；界面为常规 React 页面加自定义图谱和交互组件，数据生成等业务功能已由这些页面提供，不依赖 OpenUI Lang。页面骨架、主题变量、密度和复用组件约定见 [业务工作台界面设计指引](business_ui.md)，属于现有代码与页面约定，不是完整设计系统或所有模块的强制契约。无障碍目前依赖 Radix 焦点管理与 `1ef441c` 双视口只读核验中的局部真实键盘检查；该核验不覆盖 `1ef441c` 之后的 UI 改动、完整登录态、五类角色、读屏/辅助技术、对比度、200% 缩放或真实设备，也无自动化 a11y 验收。前端单元/构建结果与只读浏览器记录见 [文档与图谱验证记录](document_graph_validation.md) 的前端及只读浏览器主题记录；这些记录不能视为完整登录态、最新 UI 或辅助技术验收。

**待确认**：前端与设计负责人确认维持 OpenUI 组件库接入还是启用 Lang Renderer，并确认主题覆盖与组件封装约定、无障碍检查方法和浏览器支持范围。

**核对**：[package.json](../frontend/package.json)、[package-lock.json](../frontend/package-lock.json)、[main.jsx](../frontend/src/main.jsx)、[high-priority-ui-state.test.js](../frontend/tests/high-priority-ui-state.test.js)、[验证记录](document_graph_validation.md)。

## 0.8 内部 schema、LLaMA-Factory 包装与外部读取框架

**状态**：内置 schema 版本为 `alpaca.single-turn.v4`、`sharegpt.single-turn.v4`、`alpaca.multi-turn.v1`、`sharegpt.multi-turn.v1`、`grpo.parquet.v9`（读取器仍兼容历史 `grpo.parquet.v8`/`grpo.parquet.v7` 产物；v7 部件字段保持省略；v9 为每个有效 reward 关联 completion_id、prompt/prompt_id、rubric_id/version/hash 与 teacher_scoring，缺省/无效/失败评分以 reward=null 和显式 reward_status 保留而不置零）、`dpo.preference.v5`，另有 LLaMA-Factory 包装 `llamafactory.sft.zip.v2`、`llamafactory.dpo.zip.v2`。Alpaca/ShareGPT/DPO JSONL 使用递归排序对象键的规范序列化（列表顺序保留，非字符串键在排序前校验），语义等价但映射插入顺序不同的记录产生相同字节与 manifest 哈希；读取器仍接受历史 v3 产物，LLaMA-Factory v2 包内 `metadata_json` 的内层 schema 版本也可为历史 v3。内置读取/校验器 `read_alpaca_jsonl`、`read_sharegpt_jsonl`、`read_grpo_parquet`、`read_dpo_jsonl`、`read_llamafactory_sft_zip`、`read_llamafactory_dpo_zip` 与 `validate_export_content` 校验 schema、approved 状态、唯一 sample_id、来源声明、生成阶段、`stage_sources`/教师评分摘要、rubric 和奖励维度、GRPO v9 逐候选 reward 关联与评分状态、类型化 locator 与 DPO 人工选择元数据。`sharegpt.multi-turn.v1` 多轮记录另以 `conversations` 映射有序 system/human/gpt/tool 回合并在 `metadata.conversation` 内嵌规范化 `conversation.multi-turn.v1` 会话，保留工具调用/响应配对与 `tool_result_source`、澄清 `clarification`/`user_source`、think 开关、场景/图谱范围、逐轮证据与 provenance，`read_sharegpt_jsonl` 回读时逐条校验消息投影、状态/审批、证据与快照一致性并兼容既有单轮 v4/v3 读取路径；`alpaca.multi-turn.v1` 多轮记录精确包含 `instruction`/`input`/`output`/`metadata`，`instruction` 覆盖值与 metadata 及重复内容投影一致，`input` 为有序先前消息加场景上下文的确定性紧凑 JSON（复用 ShareGPT 消息投影），`output` 为最终 assistant 值（启用 think 时为显式 think 块加正文，关闭 think 时剥离逐轮 think/provenance 并拒绝保留标记），metadata 内嵌同一规范化会话并保留工具/澄清/步骤/决策链/场景快照/图谱范围/证据/provenance 绑定，`read_alpaca_jsonl` 回读时严格重建投影并拒绝未批准、重复 sample_id、证据/范围/场景/provenance/工具/澄清绑定或 think 策略漂移，同时兼容 `alpaca.single-turn.v4`/`v3`；GRPO/DPO/LLaMA-Factory SFT/DPO 的预检与正式导出对多轮样本显式拒绝并给出格式与样本 ID，LLaMA-Factory v2 reader 显式拒绝伪造多轮记录，Alpaca 与 ShareGPT 单/多轮混合制品均显式拒绝。LLaMA-Factory SFT/DPO ZIP 包仅含 `data.jsonl` 与 `dataset_info.json`：SFT `graphiti_sft` 映射 prompt/query/response→instruction/input/output；DPO `graphiti_dpo` 设置 `ranking: true` 并映射 prompt/chosen/rejected/system 同名列；原始 JSONL 训练字段外以字符串列 `metadata_json` 保存导出元数据白名单中的追溯字段（身份、审核/版本门槛、`stage_sources`、教师评分、DPO 人工偏好、模板版本/快照与 `correction_document_ids` 等），该列不是训练字段且经官方预处理后不进入训练数据集；样本存储与业务 API 仍保留完整元数据，未列入白名单的键不进入导出，关闭 think 导出时额外剔除自由文本 `think_template_snapshot`，项目读取器仍可回读旧 `data.json` 包。同一 `instruction` 的角色按格式不同：SFT Alpaca 与 LLaMA-Factory SFT 将其作为 `instruction`（官方模板中为 user/prompt 内容，SFT 无 system 列），ShareGPT 将其作为可选 system 消息，DPO 与 LLaMA-Factory DPO 将其作为 `system` 列；这是既有版本化契约，不在 SFT 中新增 system 映射；导出页、帮助手册与 README 按此说明角色差异。空白 instruction 在 ShareGPT 中省略 system 消息、在 DPO 中写为 null，不输出空 system 轮；DPO v5 读取器拒绝空白 `system` 字符串（null 表示无 system），历史 DPO v3/v4 空白值读入时归一为 null；LLaMA-Factory v2 读取器仅将其字符串列的 `''` 无 system 哨兵归一为 null，旧 `data.json` 包沿用规范 DPO 记录契约。未设置样本 instruction 时，Alpaca 与 LLaMA-Factory SFT 导出空字符串而不注入语言相关默认文本，读取器仅在 `input` 非空时接受空 instruction；导出请求可显式提供 `instruction` 覆盖全部记录并写入 manifest filters。`metadata_json` 是显式保留的非训练列，不在 `dataset_info.json` 的 columns 映射中；需要仅训练列的副本时，可在数据集导出页/API 对 LLaMA-Factory SFT/DPO 请求显式选择 `trainer_only`（默认关闭），或运行 `scripts/project_llamafactory_trainer.py`。两种入口都复用内置规范读取器的同一次有界 ZIP 解析与已校验记录（v1 `data.json` 仍可读取但不参与投影），沿用相同审批/来源门槛与 DPO 规则，再输出仅移除 `metadata_json`、保留原 `dataset_info.json` 与全部训练字段值的单独副本，并复用相同 ZIP 预算。API 入口始终先生成、校验并保留含 `metadata_json` 的规范包；响应携带带 `llamafactory.trainer-only.zip.v1` 标识与来源哈希头的派生副本，manifest 记录规范包哈希、副本哈希与 `canonical_artifact_retained: true`，导出历史下载仍是规范包。脚本输出路径必须为新路径，副本先写入同目录临时文件，再以不覆盖的原子发布落盘，已存在的文件、硬链接或符号链接不会被替换，失败不留下部分输出。该投影不是权威包，内置读取器仍要求 `metadata_json`，不得替代归档。移除 `metadata_json` 不等于脱敏训练文本，训练字段中原有内容保持不变。包装复用 `SftAlpacaExporter.to_records` 与 `DpoExporter.to_records`，保留 DPO 已批准人工偏好对及证据/审核前置门槛，ZIP 校验核对精确文件名、映射文档和底层记录校验。正式导出要求非空且非 `unknown` 的代码版本，并写入 manifest（格式、schema、筛选、快照、哈希与 7 天有效期）。DPO chosen/rejected 必须由审核者从已评分候选中带理由选择。Alpaca 与 ShareGPT 支持版本化多轮/工具/澄清导出与回读；GRPO/DPO/LLaMA-Factory 仍仅支持单轮并在导出前显式拒绝多轮样本，LLaMA-Factory v2 reader 也显式拒绝伪造多轮记录（外部训练框架多轮读取尚未验收）。独立离线容器内以合成夹具经 LLaMA-Factory 0.9.5 官方 `get_dataset_list`、`_get_merged_dataset`、`get_dataset` 对 SFT/DPO 与 think 开/关四组实际读取和分词通过；先前 v1 `data.json` 的同键异构元数据（字符串/数字）在同版本官方 Arrow 转换中失败（`21e626a` 四组失败）。内置读取器与写出器共用格式级资源上限：ZIP 输入 ≤128 MiB、`dataset_info.json` ≤1 MiB、`data.jsonl`/`data.json` ≤64 MiB、声明成员合计展开 ≤65 MiB；仅接受 `ZIP_STORED` 与 `ZIP_DEFLATED` 压缩方法（写出器使用 `ZIP_DEFLATED`），其他方法在打开成员前拒绝；读取成员前先检查压缩方法和声明大小，再按 64 KiB 分块流式读取并保留 CRC-32 校验，写出器在压缩前/返回前拒绝超限包；成员读取上限在 `ZipFile` 解析 ZIP 容器元数据后生效（容器解析仍受 128 MiB 输入上限约束）；不设压缩比门槛，合法高重复内容保持可读。

**边界**：目标训练框架版本、ShareGPT 角色命名、DPO 可选字段（prompt_id、images 等）尚未确认。开发镜像仍未安装 LLaMA-Factory、datasets、transformers、torch 或 peft，也未下载模型权重或运行训练；上述外部读取仅在独立隔离容器的离线合成夹具和本地合成分词器上验证，不代表正式训练规模、模型训练或真实已审批样本验收。正式导出仅允许 approved，未实现草稿内部测试导出；已有合成导出边界回归（空集、批次/工作集/产物字节上限、中文 UTF-8、单轮/think 开关、审核过滤与证据/provenance，见 `server/tests/test_business_export_boundaries.py`），对象存储与正式大批次边界未验收。

**待确认**：算法与训练数据负责人确认目标框架、四种内置格式与 LLaMA-Factory 包装映射、正式训练规模及真实已审批样本读取器/validator 验收方案。数据管理员确认导出审批责任人（见 0.10）。

**核对**：[exports.py](../server/graph_service/business/exports.py)、[datasets.py](../business_core/datasets.py)、[project_llamafactory_trainer.py](../scripts/project_llamafactory_trainer.py)、[test_datasets.py](../tests/business_core/test_datasets.py)、[test_llamafactory_int.py](../tests/business_core/test_llamafactory_int.py)、[test_business_export_integrity.py](../server/tests/test_business_export_integrity.py)、[test_business_export_lifecycle.py](../server/tests/test_business_export_lifecycle.py)。

## 0.9 场景版本、生成覆盖与审核评分

**状态**：场景模板状态为 draft/in_review/approved/rejected/published/inactive，仅已发布版本可实例化。修改生成新版本，使用乐观版本冲突检查。快照不可变，由 SQLite 触发器拒绝更新和删除。实例化支持输入参数、允许覆盖字段（description、initial_situation、forces、objectives、constraints、parameters）和 JSON Pointer 差异。`scenario.template.v1`（[scenario_schema.py](../server/graph_service/business/scenario_schema.py)）覆盖元信息、初始态势、兵力/单位、目标/约束、阶段、参数、计量单位/单位体系与结构化来源；校验必填/类型、时间窗与顺序、非负数量/上下界、唯一 ID/别名、force/unit/stage 引用及子集、父子引用与环、单位引用、阶段时间窗/顺序一致性及来源元数据，未知扩展键保留；旧模板缺少新字段保持可读，实例化时补默认值并重新校验。正式领域规则业务签收仍待完成。提交、发布、停用由 `data_admin`/`system_admin` 执行，模板审核由 `reviewer`/`system_admin` 执行。

**生成模板注册表**：`generation_templates` 按 `think`（思维步骤模板）和 `answer`（军事公文答案风格模板）分别保存不可变版本内容，版本生命周期同样为 draft/in_review/approved/rejected/published/inactive；`enabled` 由 `published` 状态派生，停用后不能用于新任务，重新启用需管理员操作。`data_admin`/`system_admin` 创建、复制新版本、提交、发布/启用和停用，`reviewer`/`system_admin` 审核并记录实际 `reviewed_by`、`reviewed_at`、`review_note`，操作者指定的 `reviewer` 另存为审核指派；与场景模板共用 `scenario_review_separation` 设置：启用时提交与审核均要求稳定认证用户 ID，提交人不能审核自己提交的版本，缺少可信提交记录时须由管理员重新提交，分离错误 API 返回 403、缺失可信提交记录返回 409；关闭时保持兼容的允许行为；`data_preparer`/`read_only` 只读取已发布启用版本，`reviewer` 只读取待审核版本，受限范围账号带 `graph_scope` 查询时仍校验图谱范围。版本内容、类型、标识和创建时间由触发器冻结，禁止删除版本；创建、版本变更和状态迁移与追加式 `audit_events` 同事务提交。生成请求用 `think_template_ref`/`answer_template_ref` 固定注册表版本；入队在队列写入前解析为精确内容、版本标签 `{template_id}:v{version}` 与 SHA-256，并写入不可变队列载荷，旧内联模板请求保持兼容与历史身份哈希。样本元数据保存模板 ID、注册版本、版本标签、内容快照与 SHA-256、引用自快照，阶段 provenance 记录含版本标签和内容摘要的 `prompt_version`；模板后续新版本或停用不影响已入队任务、历史样本和退回重生成。注册表当前存储 think 步骤提示词与答案风格文本，多轮结构化步骤序列仍由 TODO 6.9/6.10 的请求内 `multi_turn_steps` 管理。

**生成与审核**：生成任务固定场景快照版本且图范围一致。默认覆盖目标为 `scenario-relevant graph evidence`，覆盖单元当前仅 `graph_edge` 加场景字段证据，`coverage_scope=configured_goal_retrieval_results`，`coverage_exhaustive=false`；有界覆盖缺口迭代为显式可选策略（`coverage-iteration.v1`），`question_count` 是入库样本上限、候选尝试是独立上限（缺省 `question_count × 每目标轮次`），阈值以万分位整数比较，覆盖只按配置目标的已验证候选单元与入库样本答案证据计量，不代表人工接受；生成结果另按配置目标候选证据提供关系类型与主文档来源的候选/已覆盖/未覆盖清单（非穷尽、旧结果兼容）；无全图覆盖矩阵、主题/子图/场景类别维度或问题编辑锁定。样本状态为 draft/needs_review/approved/rejected。`reviewer`/`data_admin`/`system_admin` 可审核，rejected 与 approved preference 需填写理由，DPO 由审核者人工选择。教师评分由 `data_admin`/`data_preparer`/`system_admin` 触发，要求 2–20 个唯一候选，rubric 含维度、归一权重和 0–1 分数；approved/rejected 不可重评分。无独立奖励模型路由、评分校准或人工复核比例规定，教师评分不替代人工审核。

**场景字段证据**：`snapshot-fields.v2` 是当前生成标记：按排序键深度优先迭代遍历，字段路径按 `~0`/`~1` 转义并以 `scenario-field:{scenario_id}:{snapshot_version}:{path_sha256}` 标识；根值使用 JSON Pointer URI fragment `#`，空键子字段则是 `/`，两者不混淆。超过 64 层或下一字段路径超过 500 字符时停止下钻，在仍合法的精确路径上为剩余子树生成一条引用；excerpt 上限 2,000 字符并带 `…[truncated]` 标记，普通短值保持原 JSON 序列化。历史 `snapshot-fields.v1` 与无标记样本仍按原契约校验：完整、无界 excerpt、根路径 `/`；v1 要求引用全集，无标记样本保留历史子集兼容，未知标记版本明确拒绝。旧路径超限等不可验证情形返回校验错误而不是泄漏异常。生成、样本读取/审核、预览和导出共用同一套按版本分派的实现。

**新增需求边界**：已实现 DecisionChain 契约与 SQLite append-only/versioned 持久化（稳定链路身份/版本、图谱范围、有序步骤、步骤关系/前置条件、实体/边 UUID、证据 locator、抽取配置版本/哈希、审核状态、修正依赖、范围隔离与 schema migration），见 `server/graph_service/business/decision_chains.py`、repository 与 `server/tests/test_business_decision_chains.py`；但链路抽取、人工审核闭环、金标指标、回归与链路到场景的 m×n 组合仍未实现。现有流程仍无多轮会话/轮次 schema、工具调用消息或澄清回合开关。现有 rubric 是任务方配置后由教师模型评分，不是由图谱决策链自动归纳出的准则。除已实现的 DecisionChain 契约与持久化外，其余均为本次补充的待实施能力，不得从现有单轮或通用评分测试推断已完成。

**待确认**：业务与审核负责人确认覆盖单元分类、停止条件与预算、rubric 维度/权重/合格阈值、think/答案模板正式内容及人工审核门槛，并明确教师评分不替代人工审核。链路起止/步骤定义、链路人工复核门槛、m×n 上限与部分失败口径另见 0.12；多轮/工具/澄清策略见 0.13；链路派生 rubric 和 teacher calibration 见 0.14。

**核对**：[models.py](../server/graph_service/business/models.py)、[repository.py](../server/graph_service/business/repository.py)、[router.py](../server/graph_service/business/router.py)、[test_business_api.py](../server/tests/test_business_api.py)、[test_business_generation_api.py](../server/tests/test_business_generation_api.py)、[test_business_generation_evidence_race.py](../server/tests/test_business_generation_evidence_race.py)。

## 0.10 授权声明、保留期限、删除与导出批准

**状态**：文档来源、授权与用途声明保留，系统不自动判断权利。`data_admin`/`system_admin` 可带原因禁用或启用来源导出。禁用在同一事务内撤销并清空引用该文档的既有导出，且不可复活；重新启用不恢复旧归档。导出 7 天到期后清空内容并保留 manifest 历史。管理员可带原因撤销导出。下载时重新校验来源策略、manifest 与哈希。审计为追加式哈希链，并由触发器禁止更新和删除。

**删除意向登记（仅待审核）**：文档级删除请求当前只登记待审核意向，不执行删除。`data_admin`/`system_admin` 在文档语料与图谱范围内提交当前来源快照摘要和去掉首尾空白后再受 2000 字符上限约束的有界原因（空、含 NUL 或非法 Unicode 文本的原因被拒绝）；同一来源、同一稳定账号 ID 与同一原因的精确重试返回原回执，审计仍只有一条。来源已变化、其他账号或原因、或已有不一致的待审核请求返回固定 409，历史回执保留且不被覆盖。读取接口对有文档范围的角色只返回已授权文档状态和待审核请求是否匹配当前来源（当前来源摘要仅返回给 `data_admin`/`system_admin`），不返回原因或请求人；它在共享业务数据库的同一读取快照内同时取得持久文档行与待审核请求，并按与写入相同的身份一致性和来源校验后再投影。来源快照在 `BEGIN IMMEDIATE` 内从持久列、载荷身份与当前页面/结构块/分块重新校验；请求行与审计同事务提交，审计细节只含原因哈希与长度，不含原文或文档内容，审计失败整体回滚。该领域审计与中间件为每次请求追加的常规请求审计是两条独立记录。非法请求返回固定有界 422，不回显被拒原因或请求体。该流程不删除文件、页面、文本、图谱、样本或导出，不启动 worker，也不改变来源导出策略。

**统一来源/使用与删除状态披露**：只读认证接口 `GET /api/v1/governance/status` 按 `resource_type`、`corpus_id`、`graph_scope` 过滤并分页，沿用角色与语料/图谱范围过滤，统一公开文档、场景模板/快照、图谱范围与导出记录的来源/使用声明及当前可追踪删除状态。文档复用来源导出策略（仅暴露 `export_enabled`）和待审核删除意向（`pending_review`、请求 ID/时间、来源是否匹配当前快照、`downstream_impact=unassessed`）；导出按 manifest 返回 `active`/`expired`/`revoked`、到期/撤销/归档时间及载荷是否可用；场景模板/快照与图谱范围尚无删除流程，明确返回 `not_tracked` 与 `unassessed`，图谱范围汇总其有范围授权的文档来源声明。响应不包含删除或策略原因、请求人/操作者、存储路径、正文、页面/分块或凭据；场景 `source` 仅按白名单投影 `url`/`license`/`usage_note`/`source_reference` 字符串字段，导出 `source_document_versions` 与 `scenario_snapshot_hashes` 也按显式字段白名单逐项过滤，丢弃任意未知或嵌套私有键。旧库读取为只读且不创建来源策略/删除请求表。该接口只公开状态，不执行删除、保留期限或图谱退役。

**有界保留（定时服务 + 运维 CLI）**：[retention.py](../server/graph_service/business/retention.py) 的 `python -m graph_service.business.retention plan|run` 固定一次运行时间并派生显式截止时间（`cutoff = now - retention`），行时间戳小于等于截止时间才符合条件，恰好等于也符合。`run` 每类最多 `BUSINESS_RETENTION_MAX_BATCHES` 批、每批 `BUSINESS_RETENTION_BATCH_SIZE` 行，重复运行幂等。每次运行内按排序键游标推进，因此排在前面的畸形或尚未到期行不会无限阻塞后面的合格行；预算用尽时报告携带 `next_cursor`，`plan|run --cursor`（按类别的 JSON 对象）可在下一次有界调用中确定性地继续，游标内嵌产生它的 cutoff，仅在同类、同一 `--now` 与保留设置下被接受，游标只含最后检查的时间戳与 id/token，大小受数据库键值约束；`skipped` 只统计实际检查过但不符合条件的行，`has_more` 表示批次预算可能截断扫描。会话扫描使用两个互不重叠的索引查询（到期查询覆盖词法预过滤范围内的行并同时复核解析后的两个时间点，撤销查询只覆盖范围之外的行），因此同时到期且撤销的会话在 `plan` 与 `run` 中都只计数一次。`plan` 在只读连接上执行同一扫描，报告预计归档和清理的数量，不创建或迁移数据库，也不写文件。默认窗口：已过期/已撤销会话 30 天、已对账终态任务的旧事件 90 天、已对账终态任务行及载荷/幂等别名 90 天（`BUSINESS_JOB_RETENTION_DAYS`）、已归档导出 manifest 365 天；其余设置见 `.env.business.example`。`business-api` 是唯一定时维护所有者：启动时及每隔 `BUSINESS_RETENTION_SWEEP_INTERVAL_SECONDS`（默认 3600 秒）执行一次有界 sweep，复用同一导出过期清理（7 天到期清空导出产物 BLOB）与 `BusinessRetention.run`，每类仍受批大小和批数上限约束；sweep 的导出清理与保留阶段相互独立，单次失败只记录日志并在下一周期重试，不阻塞 API 启动或停止服务；缺失的懒建表类别跳过。SQLite `BEGIN IMMEDIATE` 与共享锁使并发 sweep、API 写入、worker 重启或多 worker 副本不会重复清理或清理在途记录。会话只删除已不可用行且不归档（避免延长 bearer 摘要的磁盘生命），未来 `--now` 的会话截止时间最多取首次运行的实际当前时间，后续批次沿用该截止时间；任务事件只在任务终态且 `domain_reconciled=1` 时归档后删除，并保留每个任务最新一条事件。终态任务保留只归档并删除已对账的 `succeeded`/`failed`/`cancelled` 行，连同剩余事件、载荷、结果、主幂等键和持久别名一起写入校验归档后在同一事务删除；`queued`/`running`/`retry_wait`、未对账终态行、仍拥有样本的任务的最新生成作业及其幂等键保持不动，活动与保留任务的幂等重放语义不变，超过保留窗口后被归档清空的键才可重新绑定，归档可通过 `restore` 幂等恢复任务、事件和别名。导出只处理 `archived_at` 已到期、manifest 可解析且内容已清空的归档行，绝不读取不一致归档行的大 BLOB，压缩为保留导出 ID、请求身份摘要与撤销状态的墓碑，因此稳定导出 ID 重放、等价请求查找与已撤销重放阻断保持原答案，完整 manifest 留在归档文件中可恢复。审计策略边界：`audit_events` 为追加式哈希链并由触发器禁止改删，自动遗留 sweep 永不清除、改写或轮转审计事件，只增加 `created_at` 与 `(action, object_ref)` 索引；`archive-audit` 只复制含完整 `previous_hash`/`event_hash` 的有界前缀到校验文件，不清理，`--after-event-id` 可从上一批末尾继续；审计长期保留、离线轮转和备份仍由运维按独立策略执行（整库备份仍支持），没有自动审计删除路径。

**归档与回滚**：归档以独占方式创建仅属主可读写的 `<name>.partial` 流式写入，flush/fsync 后原子改名，并 fsync 目录项；目录 fsync 失败同样视为发布失败。归档前逐级 fsync 目录链，每次重试也重新同步已存在的上级目录，之后才允许提交。旁车 manifest 记录 SHA-256 与行数；回读实际旁车与数据文件、绑定完整元数据校验通过后，源行删除、归档元数据、墓碑和维护审计在同一 `BEGIN IMMEDIATE` 事务内提交。任一步失败回滚数据库并移除本次已发布文件（仅该次发布的文件；提交结果不确定时保留文件供排查），不会被当作已提交归档；归档总字节、单条记录、行数以及读取/恢复内存均有上限，批次按实际 UTF-8 序列化记录大小选出最大可容纳前缀，单条记录即使在空归档中也放不下时留在原处并在 `deferred`（审计归档另列事件 ID）中显式报告，不会永久卡住后续行；恰好可容纳但放不进当前归档的记录在游标越过它之前停止批次，留待下次。恢复按记录流式处理。`restore --archive-id` 重新校验文件，拒绝被更新墓碑取代的旧归档，保持归档/不可下载状态与撤销状态，只补齐缺失行，已存在行优先，残缺父行跳过，重复恢复幂等。生产 SQLite 上的并发运行由 `BEGIN IMMEDIATE` 串行化，批内重新检查保护条件。

**边界**：来源禁用只阻断导出预检、正式导出和下载；样本读取继续按自身角色与范围授权。来源禁用不删除原文件、页面、抽取文本、图谱或样本。定时保留只覆盖上述有界类别，仍没有删除审核/批准执行、处理副本删除或图谱事实退役；删除请求接口只登记待审核意向。归档目录必须放在持久卷并在备份范围内，否则无法恢复；归档文件本身没有自动轮转/异地复制，磁盘容量告警也尚未内置。数据库管理员直接篡改 SQLite 文件未防护。正式导出仅做角色授权：`data_preparer`/`data_admin`/`system_admin` 可导出，导出列表对 `reviewer`/`read_only` 可见但受范围过滤；无具名审批人流程。保留期限、删除流程与审批责任人仍需业务确认；当前 7 天导出清理加有界定时保留不等于完整业务保留策略。

**待确认**：业务负责人、数据治理/法务建议与安全负责人共同确认原文件、页面、文本、提示、样本、导出与审计的保留期限，删除请求流程与责任人，导出批准责任人和声明合规口径。

**核对**：[source_policy.py](../server/graph_service/business/source_policy.py)、[source_deletion.py](../server/graph_service/business/source_deletion.py)、[source_deletion_router.py](../server/graph_service/business/source_deletion_router.py)、[governance.py](../server/graph_service/business/governance.py)、[governance_router.py](../server/graph_service/business/governance_router.py)、[exports.py](../server/graph_service/business/exports.py)、[retention.py](../server/graph_service/business/retention.py)、[business_app.py](../server/graph_service/business_app.py)、[DocumentDeletionRequest.jsx](../frontend/src/DocumentDeletionRequest.jsx)、[test_business_source_policy.py](../server/tests/test_business_source_policy.py)、[test_business_source_deletion.py](../server/tests/test_business_source_deletion.py)、[test_business_governance_status.py](../server/tests/test_business_governance_status.py)、[document-deletion-request.test.js](../frontend/tests/document-deletion-request.test.js)、[test_business_export_lifecycle.py](../server/tests/test_business_export_lifecycle.py)、[test_business_retention.py](../server/tests/test_business_retention.py)、[test_business_retention_scheduler.py](../server/tests/test_business_retention_scheduler.py)。

## 0.11 模块边界、API/事件契约与部署单元

**状态**：代码已按职责拆包和路由：身份权限（auth/identity/auth_router）、场景与任务（router/repository）、文档解析（documents_router/document_store/page_enrichment）、图谱（graph_router/graph_ingestion/graph_resolution/graph_corrections/provenance/retrieval）、生成与审核评分（generation_router/generation）、导出（exports）、队列运维（jobs/jobs_router/worker/source_policy）。模块共享 `BusinessRepository`（SQLite）与 `DocumentStore` 本地卷，图谱通过 Graphiti 客户端接口访问 Neo4j。任务进度经 `/api/v1` 状态接口与持久事件查询，不依赖浏览器长连接。当前模块职责、依赖方向/例外与 `/api/v1/jobs` v1 契约见 [业务模块契约](business_module_contracts.md)。

**边界**：尚未禁止模块直接读写其他模块私有表；依赖方向、模块间 API/事件 schema、错误语义与兼容策略仍未完整落实。当前仅有 [test_business_module_contracts.py](../server/tests/test_business_module_contracts.py) 的关键依赖方向与 `/api/v1/jobs` v1 契约回归，以及 [test_business_jobs.py](../server/tests/test_business_jobs.py) 的队列基础测试（TODO 1.16、1.17 未完成），不代表所有模块已有完整契约测试。无模块间消息总线，队列事件表即持久事件流。生产部署单元为 `web`、API、worker、Neo4j；拆分服务须有独立扩展或隔离依据，目前没有拆服务决策。

**待确认**：架构负责人确认首期模块化单体加 worker 的边界、依赖方向、私有数据与共享契约归属、API/事件兼容策略，并决定是否仅为明确扩展或隔离需求拆分服务。

**核对**：[business_app.py](../server/graph_service/business_app.py)、[router.py](../server/graph_service/business/router.py)、[graph_router.py](../server/graph_service/business/graph_router.py)、[jobs.py](../server/graph_service/business/jobs.py)、[docker-compose.business.yml](../docker-compose.business.yml)、[business_module_contracts.md](business_module_contracts.md)、[test_business_module_contracts.py](../server/tests/test_business_module_contracts.py)、[test_business_jobs.py](../server/tests/test_business_jobs.py)、[check_business_traceability.py](../scripts/check_business_traceability.py)、[追踪矩阵](business_requirements_traceability.md)。

## 0.12 决策链结构与 m×n 组合预算

**当前状态**：图谱具备实体、关系、episode 和文档来源定位，部分关系有人工复核指纹；已实现 DecisionChain 契约与 SQLite append-only/versioned 持久化（稳定链路身份/版本、图谱范围、有序步骤、步骤关系/前置条件、实体/边 UUID、证据 locator、抽取配置版本/哈希、审核状态、修正依赖、范围隔离与 schema migration），见 `server/graph_service/business/decision_chains.py`、repository 与 `server/tests/test_business_decision_chains.py`。链路抽取、人工审核闭环、金标指标、回归与链路到场景的 m×n 组合仍未实现。现有生成以场景快照和配置目标检索为主，未创建 `m` 条链路与 `n` 个场景的笛卡尔组合，也没有组合级进度与失败原因。

**待决策**：定义链路起止条件、步骤类型、边/前置条件语义、跨章节和跨文档连接准则、推断/显式关系区分、缺失/冲突步骤表达、版本失效策略及人工审核门槛。确认 m×n 的最大规模、批次/并发和预算上限、何时记录为失败或跳过、是否允许部分组合导出，以及覆盖报告的统计口径。预计规模应在任务启动前可见，预算截断必须留下记录。

**验收边界**：链路每一步需能关联图谱事实和文档 locator；结构 trace、来源完整性和 LLM 自评不能单独作为链路语义准确率。只有指定金标和领域复核结果才能支撑准确性声明。

## 0.13 多轮步骤、工具交互与澄清开关

**当前状态**：现有数据模型和导出 schema 仅覆盖单轮样本。没有会话/轮次版本化模板、工具目录/结构化 tool messages、工具响应来源标注或澄清开关。

**待决策**：确认最大轮数、上下文/token 预算与截断规则、历史继承和重检索策略、场景快照是否允许轮间更新、工具名称及 schema、错误/重试/终止状态、工具结果来源及验证方式、澄清开关默认值和触发规则。澄清响应需明确区分实际用户输入、用户提供的合成样例、场景字段取值和模型模拟内容。若目标框架不支持相应角色/工具消息，须由数据负责人选择拒绝导出或版本化转换。

**安全与数据边界**：项目只制备和校验训练对话，不实际执行外部业务工具。所有工具响应都要标明来源，不得将模拟返回写成真实系统交互。

## 0.14 决策链路驱动的 GRPO rubric

**当前状态**：已有版本化 rubric schema、外部 LLM 多候选评分、逐维分数/理由校验和评分摘要；现有评分使用任务配置的通用 rubric，没有决策链到准则的生成映射、会话级 completion 定义、reward 校准结果或具名人工抽样比例。

**待决策**：确认如何把链路步骤/依赖映射为可判定评分维度，教师模型可观察的证据输入，尺度/权重/合格阈值、同 prompt 候选组大小、完整多轮 trajectory 的评分粒度，以及缺失/格式异常/教师超时的处理方式。确定教师模型与评分 prompt 版本策略、人工抽样和校准指标；reward 是否只用于训练或也参与候选筛选，须明确区分。教师高分不能单独绕过事实证据与人工审核门禁。

**验收边界**：每个有效 reward 要与问题、链路/场景组合、具体候选 completion、rubric 和教师输入证据逐一关联。统计校准/偏差评测属于后续综合质量评测，不等于基本评分字段已保存。
