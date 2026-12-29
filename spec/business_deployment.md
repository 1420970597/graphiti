# 业务应用部署基线

该部署基线运行独立 B/S 业务应用，不将 Graphiti 参考 REST API 或 MCP Server 暴露到业务网络。当前实现用于单节点开发和首期验证，SQLite 元数据、Docker 文件卷与单进程 API 不能视为已完成的高可用生产方案。部署/存储/身份/LLM 出口/保留的首期决策基线见 [阶段 0 决策记录](business_decisions.md) 0.2、0.3、0.6、0.10 与机器可校验的 [决策记录](business_decision_records.json)（均为待签收，不表示业务签收）。

## 开发环境

开发 Compose 从仓库根目录的 `.llm_config` 读取 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL_ID`，并可选读取 `EMBEDDING_MODEL_ID`、`EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`。首次配置仅在文件不存在时复制 `.llm_config.example` 到 `.llm_config`，并执行 `chmod 600 .llm_config` 将权限限制为仅当前用户可读；已有文件保持不动。`.llm_config` 由 Compose `env_file` 按 dotenv 规则解析，不是 shell 脚本：含 `$`、`#`、空格或引号的值应整体使用单引号（见下文“环境变量引号与转义”）。该文件不进入 Git 或 Docker 构建上下文。外部嵌入模型的向量维度需通过 `EMBEDDING_DIM` 配置，当前测试模型为 4096 维；本地多语言后备模型会补零到此维度。

启动本地容器：

```sh
docker compose -f docker-compose.dev.yml --profile integration up -d neo4j business-api business-worker web-dev
```

开发 Compose 的 `business-api` 通过 `depends_on` 以 `service_healthy` 等待 `neo4j` 后再启动，并设置 `restart: unless-stopped`；因此上述启用 `integration` profile 的冷启动不会在 Neo4j 建库期间先建索引失败。`neo4j` 仍仅在 `integration` profile 中启用，依赖声明使用 `required: false` 以保留未启用该 profile 的 `app-dev`、测试和 `--no-deps` 调用。开发 Compose 保持原有默认项目名（本仓库目录下为 `graphiti`）；不要与业务部署或根目录参考 Compose 共用项目名和卷。

开发页面按显式 `0.0.0.0:5173:5173` 绑定，Vite 在 `web-dev` 容器内监听 `0.0.0.0`，授权主机或网段可通过 `http://<host-address>:5173/` 访问。该绑定是为受信任的本地/局域网开发访问保留的，不是对任意网络的开放许可：能访问 5173 的客户端也能通过 Vite 的 `/api` 代理使用登录、bearer 会话凭证和全部已认证 API 请求，因此把 `business-api` 的直接宿主机端口限制在回环地址 `127.0.0.1:8010` 并不能把 API 与 5173 隔离。应使用宿主机防火墙、受信任网段或其他网络限制只允许授权来源访问 5173；不需要远程访问时可在本地覆盖为回环绑定，但不要把这个开发栈暴露到不可信网络。首次启动时，在未跟踪的 `.env` 文件或部署环境中配置 `BUSINESS_AUTH_BOOTSTRAP_USERNAME` 和高强度 `BUSINESS_AUTH_BOOTSTRAP_PASSWORD`，不要将真实密码提交到 Git。根 `.env` 也按 Compose dotenv 解析：含 `$`、`#`、空格或引号的值整体使用单引号（见下文规则）。用户表为空且未配置 bootstrap 凭据时，API 启动失败关闭。首个管理员创建后可从部署环境移除这两个变量，已有用户数据库启动不再依赖它们。开发 API 端口仅映射到宿主机回环地址 `127.0.0.1:8010`。图谱服务使用 Graphiti 的 Neo4j 驱动。

开发栈只用于本地开发：`Dockerfile.dev` 仍是 root 工作流，`app-dev`、`business-api` 和 `business-worker` 以 root 运行并把整个仓库 `.:/workspace` 绑定挂载，未跟踪的 `.llm_config`、`.env`、本地 PDF 和数据库对容器可见且可被容器改写，这不是保密或权限边界。`web-dev` 也以 node 镜像默认的 root 用户运行，但只挂载 `frontend/`，启动时用 `npm ci` 按锁文件把依赖安装到命名卷 `frontend_node_modules`，避免把 root 所有的 `node_modules` 写回宿主源码目录；源码仍来自绑定挂载，HMR 不变。开发容器、命名卷和 5173 端口只应承载临时或本地数据，不要把真实生产密钥或生产数据交给开发栈；需要非 root、只读根文件系统等隔离时应使用生产 Compose。

外部嵌入模型未配置时，服务使用缓存于持久卷的本地多语言 FastEmbed 模型。图谱范围会绑定嵌入服务、模型和向量维度；更改配置后必须使用新范围或先迁移已有图谱数据。外部嵌入服务通过 `EMBEDDING_MODEL_ID`、`EMBEDDING_API_KEY` 和 `EMBEDDING_BASE_URL` 配置，当前已验证模型输出为 4096 维。未配置有效外部聊天模型密钥时，PDF 仍可解析并留存在业务库中，但 Graphiti episode 抽取不会成功。API 会保留失败状态，不能把“上传成功”解释为“已入图谱”。扫描页 OCR 和图片描述通过文档页面操作提交页面视觉识别任务调用外部视觉模型。入图前默认阻止含未完成识别页面的文档；只有显式确认仅摄取当前已提取文本后才会入图，已提取的文本仍参与入图，尚未识别的内容不纳入。

业务 API 已提供场景版本与快照、文档登记和页级增强、Graphiti 摄取、带来源校验的图谱检索、单轮问题/think/答案生成、教师评分、人工审核、偏好对和 Alpaca/ShareGPT/GRPO/DPO 导出接口。检索接口只报告当前查询返回的实体、关系和来源，不代表全图覆盖率。以下为已记录的既有验证结果，不是本轮部署配置检查重新执行业务测试的结论。开发验证使用实际上传的两本公开书籍原页节选、聊天模型、视觉模型和嵌入模型完成了 OCR、分别入图及同范围检索。返回结果包含两份文档来源且没有未验证来源。另对一本 170 页原书完成全文文本解析和图谱摄取，27/27 个分块成功，图谱查询返回 25 条均可验证的关系证据。该结果仅说明这本书的文本分块摄取及查询证据校验通过，不代表该书全部页面的图像/OCR 已处理，也不代表整个语料库覆盖完整。另有一本 437 页扫描 PDF 已记录完成 437/437 页真实视觉识别及 140/140 个分块入图，图谱检索返回 10 条关系、11 个来源引用且 `unverified_source_count=0`；该结果证明任务完成及来源校验通过，不代表关系事实准确率或整个语料库覆盖已达到验收。旧记录的完整性报告因迁移将页数标为未验证，已用两种 PDF 读取器确认原文件为 437 页，第 9、11、25、437 页近乎空白；OCR 重复页诊断 v2 忽略少于 8 个字符的重复短文本（如 `USN`），但仍保留 OCR 内容和来源块，应用启动迁移会重算旧版本报告。人工复核还发现一条关系引用定位在 p128–131 而明确意图描述位于 p125，另有三条关系是缺少具体战术依据的宽泛归纳，仍需抽样审计和标注评测。

## 部署环境

仅在文件不存在时，将 `.env.business.example` 复制到仓库外受保护部署文件 `$HOME/.config/graphiti/.env.business`（权限 `600`，不纳入版本控制）；若文件已存在，原地保留并编辑，不要覆盖——它可能含真实部署凭据。设置唯一的初始管理员用户名和强密码、外部 LLM 与 Neo4j 凭据以及 `BUSINESS_CODE_VERSION`；如需在镜像回退与 OCI 标签中记录构建修订，也在同一 env 文件设置 `VCS_REF`。

仓库跟踪的示例文件故意不完整：`LLM_API_KEY`、`LLM_MODEL_ID`、`NEO4J_PASSWORD`、`BUSINESS_AUTH_BOOTSTRAP_USERNAME` 与 `BUSINESS_AUTH_BOOTSTRAP_PASSWORD` 均留空，因此刚复制且未编辑的文件无法启动业务栈。`LLM_API_KEY` 或 `NEO4J_PASSWORD` 为空时 Compose 拒绝渲染配置；用户表为空且没有管理员时 API 拒绝启动。首次启动必须设置真实 `LLM_API_KEY`、唯一的 `NEO4J_PASSWORD`，并同时设置两个 bootstrap 值以创建初始管理员；管理员就绪后应再次清空这两个 bootstrap 值，已有用户数据库会忽略它们并在不设置时正常重启。已公开的 `replace-with-...` 模板占位值会被拒绝：数据库密码占位会使启动直接失败，LLM/嵌入占位会让 `/readyz` 保持不可用，因此栈不会在模型调用必然失败时显示健康。旧版模板副本若仍保留已公开的示例 bootstrap 密码，首次启动会以固定错误消息失败且不创建任何账户。已有部署的 env 文件与数据库保持原样：本次模板变更不会轮换密钥，也不会迁移已保存的用户。用户账户、角色、语料范围、图谱范围和登录会话存放在业务 SQLite 数据库中。密码使用 scrypt 哈希，数据库只保存随机会话令牌的 SHA-256 摘要。管理员可通过系统设置创建和停用用户、分配角色与范围、重置密码。角色包括 `data_admin`、`data_preparer`、`reviewer`、`read_only` 和 `system_admin`。非管理员账户必须配置所需的语料和图谱范围，未配置范围的账户不具备相应范围访问权限。`data_admin` 与 `system_admin` 可跨范围访问。bootstrap 环境变量只在用户表为空时使用，首位管理员就绪后可从部署环境移除，后续账户变更以数据库记录为准。

```sh
set -eu
BUSINESS_ENV="$HOME/.config/graphiti/.env.business"
mkdir -p "$(dirname "$BUSINESS_ENV")"
if [ ! -e "$BUSINESS_ENV" ]; then
  cp .env.business.example "$BUSINESS_ENV"
  chmod 600 "$BUSINESS_ENV"
fi
```

编辑 `$BUSINESS_ENV` 后再启动服务：

```sh
set -eu
docker compose -p graphiti-business --env-file "$HOME/.config/graphiti/.env.business" \
  -f docker-compose.business.yml up --build -d
```

### 环境变量引号与转义

`.env.business` 由 `docker compose --env-file` 以 Compose dotenv 解析，不是 shell 脚本。在未加引号或双引号的 dotenv 值中，Compose 会展开 `$NAME`/`${NAME}`（未设置时警告并置空），未加引号值中空白后的 `#` 开始注释、首尾空白被裁剪，其余内部空格保留；未加引号或双引号中的字面 `$` 必须写成 `$$`（双引号内也可写 `\$`），双引号还会解释反斜杠转义。含 `$`、`#`、空格或引号的值应优先整体使用单引号，例如 `NEO4J_PASSWORD='pa$word # with spaces'`。

单引号内所有字符均为字面量，包括 `$`、`#`、空格和双引号；不要再在单引号内把 `$` 写成 `$$`，否则会得到两个字面 `$`。值本身含单引号时，可改用双引号并转义 `\`、`"`、`$`，例如 `BUSINESS_AUTH_BOOTSTRAP_PASSWORD="it's a \$ecret # 1"`。不要把 dotenv 文件当作 shell 脚本 `source`；开发根 `.env` 与 `.llm_config`（`env_file`）遵循相同的 Compose dotenv 引号规则。shell 环境变量优先于 `--env-file`，且 Compose 替换时不会再次按 dotenv 解析其值；通过 shell 设置时应遵循 shell 引号规则（如 `export NEO4J_PASSWORD='pa$word # with spaces'`）。交互式 shell 的双引号仍会展开 `$`，且 shell 中 `$$` 是进程号，不能把 Compose dotenv 的 `$$` 转义照搬到 shell 赋值。

### 可选配置与默认值

`.env.business` 仅配置 `docker-compose.business.yml` 显式传入的值。`LLM_API_KEY` 与 `NEO4J_PASSWORD` 为必填（缺失时 Compose 拒绝渲染配置）；空数据库首次启动必须同时提供 `BUSINESS_AUTH_BOOTSTRAP_USERNAME` 与 `BUSINESS_AUTH_BOOTSTRAP_PASSWORD`，首位管理员创建后可留空。只设置其中一项会启动失败；即使提供了用户名，已公开的 `replace-with-...` 占位 bootstrap 密码也会被拒绝。`/readyz` 的 `checks.llm` 与 `checks.embedding` 会报告占位或缺失的模型凭据配置（嵌入未配置远程模型时为 `not_configured`，使用本地模型）。正式导出优先读取 `BUSINESS_CODE_VERSION`，未设置或为空时回退到镜像内置的 `VCS_REF`。最终版本去除首尾空白后为空或为 `unknown` 时，仍可启动并使用导出预览。其余设置因 Compose 提供默认值或应用派生持久默认路径而保持可选：

- `BUSINESS_WORKER_CONCURRENCY`（1-16，默认 4）与 `BUSINESS_PAGE_ENRICHMENT_CONCURRENCY`（1-4，默认 2）分别控制 `business-worker` 的任务并发和批量页增强页级并发。每个作业尝试另有基于单调时钟的总时限/无进展时限：生成 1 小时/5 分钟、文档入图 4 小时/15 分钟、页增强 2 小时/15 分钟；租约续期不计为进展，超时后先取消下游，能排空的尝试才按有界策略重试，不能排空的尝试直接终态。PDF 渲染和同步 SDK 调用运行在原生线程中，asyncio 取消不能强制终止线程；业务写入仍由作业租约围栏保护，同时运行的作业尝试（含未排空的保留任务）合计不超过 `BUSINESS_WORKER_CONCURRENCY` 个，占满后暂停领取新作业。
- `BUSINESS_JOB_ACTIVE_LIMIT`（默认 200）与 `BUSINESS_JOB_ACTOR_ACTIVE_LIMIT`（默认 50）由 `business-api` 读取，在同一入队写事务内分别限制全局活动任务积压和单个已认证账号的活动任务数；精确幂等/活动资源重放不受上限影响，超限分别返回固定脱敏 503 与 429。旧任务没有可信账号归属时只计入全局积压。`system_admin`/`data_admin` 可通过 `GET /api/v1/jobs/queue-depth` 查看聚合深度和配置上限。
- `BUSINESS_MODEL_CALL_CONCURRENCY`（1-16，默认 4）、`BUSINESS_MODEL_CALL_ACTOR_CONCURRENCY`（1-4，默认 1）、`BUSINESS_MODEL_CALL_ACTOR_WINDOW_LIMIT`（默认 30）与 `BUSINESS_MODEL_CALL_ACTOR_WINDOW_SECONDS`（默认 900）由 `business-api` 读取，限制直接单页增强与教师评分等同步模型调用的全局并发、每账号并发和每账号滚动窗口；超限立即返回固定脱敏 503/429 与 `Retry-After`，不排队等待。
- `BUSINESS_GRAPH_INGESTION_WINDOW`（1-64，默认 4）限制每个 API/worker 进程内单图谱并发摄取单元数。
- `BUSINESS_GRAPH_INGESTION_STATE_PATH` 留空时在持久 `business_data` 卷内派生 `/data/business.db.graphiti-ingestion.sqlite3`，与 `/data/business.db` 位于同一目录且文件名不同；如显式配置，必须使用持久 SQLite 路径并与 `BUSINESS_DATABASE_PATH` 分离。
- `BUSINESS_RETENTION_ARCHIVE_PATH` 是保留归档目录，Compose 默认 `/data/business-retention-archive`。它必须位于持久卷并纳入备份，否则已清理的会话、任务事件、终态任务/幂等别名和导出 manifest 无法恢复。`business-api` 是唯一定时维护所有者：启动时及每 `BUSINESS_RETENTION_SWEEP_INTERVAL_SECONDS`（默认 3600 秒）运行导出到期清理与有界保留 sweep；`BUSINESS_SESSION_RETENTION_DAYS`（默认 30）、`BUSINESS_JOB_EVENT_RETENTION_DAYS`（默认 90）、`BUSINESS_JOB_RETENTION_DAYS`（默认 90，已对账终态任务行、载荷、结果和幂等别名）、`BUSINESS_EXPORT_MANIFEST_RETENTION_DAYS`（默认 365）以及 `BUSINESS_RETENTION_BATCH_SIZE`/`BUSINESS_RETENTION_MAX_BATCHES` 见 `.env.business.example` 和决策记录 0.10。sweep 失败仅记录日志并在下一周期重试；活动/未对账任务和仍保留任务的幂等键保持不动，并发 API/worker 写入由 SQLite 事务串行化。`audit_events` 为追加式哈希链，自动 sweep 永不删除或轮转审计行；审计备份/轮转由运维按独立策略通过 CLI `archive-audit` 或整库备份执行。
- `BUSINESS_AUDIT_READ_SAMPLE_RATE`（0.0-1.0，默认 1.0）由 `business-api` 读取。默认完整请求审计；仅在运维显式调低时，已认证、成功（<400）、安全方法且精确命中非敏感元数据白名单（当前只有 `GET /api/v1/documents/formats`）的请求级审计才可能被采样跳过；写操作、失败读取、登录/会话、事务内审计与白名单外读取永不采样，设置读取失败时回退完整审计。
- `BUSINESS_SCENARIO_REVIEW_SEPARATION`（默认 `false`）是四眼原则的部署默认值。系统管理员可在系统设置的“场景审核四眼原则”开关中保存运行时值；已保存值优先于该环境变量，未保存过时沿用环境默认值。开启后，场景模板版本的提交人不能审核自己提交的同一版本（批准和拒绝都会被拒绝并返回可操作的错误），其他具备审核权限的账户仍按现有状态机审核；提交人身份取自服务端会话关联的稳定用户 ID，而不是客户端字段或用户名。设置变更写入审计记录。发布、停用、复制和任务快照行为不变。升级前已处于待审核且没有可信提交人记录的历史版本，会提示由数据管理员重新送审以记录提交人，重新送审后可继续正常审核；已发布的历史模板不受影响。
- `BUSINESS_EXPORT_DOWNLOAD_VALIDITY_DAYS`（1–3650，默认 7）是导出下载有效期的部署默认值。仅 `system_admin` 可在系统设置中读取并保存 `export_download_validity_days` 运行时覆盖（写入审计，已保存值优先于环境默认值）。每个导出创建时把当时解析出的有效时长固化为不可变 manifest 的 `expires_at` 快照，后续修改设置或重复导出不延长既有导出有效期。无效或越界值在仓库构造、系统设置 API 和系统设置更新边界被拒绝，不支持的别名键也被拒绝，均不会回退或截断。
- `GRAPHITI_NEO4J_FULLTEXT_CANDIDATE_LIMIT` 同时转发给 `business-api` 与 `business-worker`，限制 Neo4j 全文索引每次查询返回的候选命中数。留空（默认）不设索引级上限，保留精确的过滤后召回与排序；设置为 1–2,147,483,646 的整数可约束热词查询，但过滤器会淘汰高分候选，过小的上限可能隐藏本应返回的结果。建议至少取所服务的最大搜索 limit 的两倍；语义、基准与无效值告警见 `docs/neo4j-fulltext-candidate-limit.md`。
- `BUSINESS_NEO4J_HEAP_SIZE`（默认 `2G`）、`BUSINESS_NEO4J_PAGE_CACHE_SIZE`（默认 `512M`）、`BUSINESS_NEO4J_GC_LOG_MAX_SIZE`（默认 `20M`）与 `BUSINESS_NEO4J_GC_LOG_KEEP_NUMBER`（默认 `5`）只由 `neo4j` 服务读取，分别映射到 JVM heap 初始/最大值、page cache 和 GC 日志轮转。内存默认值对应 4 GiB 限额的官方建议；覆盖时保持 heap + page cache 不超过 3G，并重建 `neo4j` 服务。日志保留与卷的运维契约见“运行身份、持久卷属主与资源上限”。
- `LLM_BASE_URL`、`LLM_MODEL_ID`、`EMBEDDING_MODEL_ID`、`EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`、`EMBEDDING_DIM`（默认 4096）与 `GRAPHITI_EMBEDDING_MODEL` 用于选择模型端点和模型；`EMBEDDING_MODEL_ID` 留空时使用缓存于 `/data/models` 的本地 FastEmbed 模型，设置外部嵌入模型时必须同时提供 `EMBEDDING_API_KEY` 与 `EMBEDDING_BASE_URL`。
- `BUSINESS_WEB_BIND`（未设置时默认 `0.0.0.0`）与 `BUSINESS_WEB_PORT`（默认 8080）分别选择宿主机映射到 web 容器 8080 监听端口的绑定地址和端口；`.env.business.example` 设为 `127.0.0.1` 仅供本机访问，应由同机 TLS 反向代理转发，只有在宿主机防火墙保护的授权网络中才应改为 `0.0.0.0` 或具体接口地址。`NEO4J_USER` 默认 `neo4j`；`VCS_REF` 为可选镜像构建元数据和回退值。

Compose 固定 `/data` 业务数据库与文档路径、`GRAPHITI_TELEMETRY_ENABLED=false` 和 `BUSINESS_TRUST_PROXY_HEADERS=true`（只表示信任前端覆盖后的单一 `X-Real-IP`，不表示信任任意客户端转发头；外层代理信任另见“外层 TLS 代理与真实客户端地址”）；未由 `docker-compose.business.yml` 转发的设置（例如服务端会话 TTL）保持代码内置默认值。

### 上传大小与临时存储

文档登记各层的上限与默认行为：

| 层 | 上限 | 默认行为 |
| --- | --- | --- |
| 前端预检 | `GET /api/v1/documents/formats` 的 `max_file_bytes`（512 MiB） | 选择或提交时只读 `file.size`；超限不读取文件内容，接口不可用时回退到同一常量 |
| web 代理，文档登记路由 | 513 MiB 整请求 | 覆盖 512 MiB 文件及 multipart 边界、字段头和元数据；请求体流式转发，不写入 web tmpfs |
| web 代理，其他路由 | 512 MiB 整请求 | 保持 nginx 默认请求缓冲 |
| API 单文件 | 512 MiB | 超过时返回 413；路由按 1 MiB 分块暂存到 `BUSINESS_STORAGE_PATH` 并原子发布 |
| API `/tmp` | 600 MiB tmpfs | 每个 API 进程最多准入 1 个登记请求；Starlette 对超过 1 MiB 的文件部分按请求暂存，513 MiB 整请求上限按该进程 600 MiB tmpfs 契约约束 |

512 MiB 是代码上限。文档登记路径预留 1 MiB，用于正常 multipart 请求的元数据、边界和字段头。`DocumentRegistrationFields` 的文本字段上限合计 7,400 个字符，按每字符最多 4 个 UTF-8 字节计，字段值约占 29 KiB，另外还有少量数值和枚举字段。该路径使用 HTTP/1.1 向上游转发，使带 `Content-Length` 和分块传输的请求都可流式转发。

资源权衡：`business-api` 保持 2 GiB 内存上限与 600 MiB `/tmp`。每进程 1 个登记信号量在认证、授权和请求体上限检查之后、multipart 解析前生效：同一 API 进程最多准入一个登记请求，其 513 MiB 整请求上限按该进程 600 MiB `/tmp` 契约约束；这只是单进程与其 `/tmp` 配额的边界，不构成多进程、聚合或其他临时文件的容量保证。已声明超限请求先返回 413，准入等待超时返回固定 429 与 `Retry-After`，被拒绝请求不读取请求体。扩大 tmpfs 会占用同一内存预算并挤压 PDF 解析所需内存，因此保持现配额并明确该边界。`web` 容器保持 768 MiB 内存与 600 MiB `/tmp`，文档登记请求体不再占用其 tmpfs；其他路由仍按各自整请求上限缓冲。若部署在外层 TLS 代理之后，该代理的请求体上限也必须至少允许 513 MiB，并应同样流式转发，否则文档登记仍会在更外层被拒绝。`web` 代理将 `/api/` 与普通路由的请求体/代理读写超时设为 630s，文档登记路由的三项请求与代理超时设为 1860s，均严格大于前端 10 分钟长请求和最长 30 分钟上传预算，使浏览器先触发超时并显示“可能已处理/已登记/已生成”的恢复提示；外层 TLS 代理也必须允许同样的长请求时间，否则仍可能在更外层提前返回 408/504。

新部署统一使用显式独立项目 `-p graphiti-business` 与上述仓库外受保护 env 文件。已有部署升级必须沿用其现有项目名和卷，不能盲目换名、重建或删卷，也不能与开发或参考栈共用项目名；旧部署若仍与开发或参考栈同名，应先备份并规划隔离迁移，不要直接切换项目名或删除数据卷。

前端宿主端口在 `BUSINESS_WEB_BIND` 未设置时默认绑定 `0.0.0.0:8080`，可通过 Docker 主机地址访问；`.env.business.example` 将 `BUSINESS_WEB_BIND` 设为 `127.0.0.1`，只监听回环地址。仅本机访问时应由同机 TLS 反向代理终止 HTTPS 并转发到 `127.0.0.1:8080`，不要把明文 HTTP 暴露到其他主机；需要从其他主机直接访问时，才显式设置 `0.0.0.0` 或具体接口地址，并用宿主机防火墙限制授权网络。web 容器对 SPA、静态资源、API 与错误响应统一发送 CSP、`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、`Referrer-Policy: no-referrer` 与 Permissions-Policy；纯 HTTP 监听不发送 HSTS（浏览器在 HTTP 上会忽略），若部署在反向代理后面，应由外层 TLS 代理终止 HTTPS、补充 HSTS 并限制访问来源（真实客户端地址的可信传递见“外层 TLS 代理与真实客户端地址”）；也应通过宿主机防火墙限制未授权网络。API 不发布宿主机端口，Neo4j 只加入内部 `graph` 网络，业务 SQLite 文件和 PDF 文件保存在 `business_data` 卷中，Neo4j 持久数据保存在 `neo4j_data` 卷中，Neo4j 运行日志保存在独立的 `neo4j_logs` 卷中。

部署环境必须把 `BUSINESS_CODE_VERSION` 设置为本次实际发布版本或源码提交修订号，不要保留示例中的空值或填写 `unknown`。生产 `business-api` 与 `business-worker` 共享 `graphiti-business-backend:local` 镜像引用以及相同的显式 `build` 契约（仓库根目录 context、`server/Dockerfile.business`、相同的 `VCS_REF` 构建参数）。Compose 将部署环境中的 `VCS_REF` 仅作为构建参数传入；`Dockerfile.business` 将其写入镜像内置 `ENV VCS_REF` 以及 OCI 标签 `org.opencontainers.image.revision`。该标签只反映构建时提供的修订字符串，不是对镜像内源码或构建来源的已验证证明。运行时非空且非 `unknown` 的 `BUSINESS_CODE_VERSION` 优先；只有其未设置或为空时，应用才回退读取镜像内置的 `VCS_REF`（Compose 不把 `VCS_REF` 注入运行时环境）。缺失、空值或 `unknown` 不会阻止 API/worker 启动，导出预览（`POST /api/v1/datasets/export/preview`）仍可返回结果并在 `warnings` 中提示 `production code version must be explicitly configured and cannot be unknown`；但正式导出（`POST /api/v1/datasets/export`）会以 HTTP 422 拒绝，不会生成 manifest 或下载文件。只有设置为非空且非 `unknown` 的实际版本后，manifest 才会记录该代码版本并允许正式导出。开发 Compose 默认注入 `development` 仅用于本地开发，不能作为生产版本。

更改 `VCS_REF` 属于构建期变更：必须重建共享后端镜像，并同时重新创建 `business-api` 与 `business-worker`。仅执行 `docker compose build` 不会替换正在运行的容器；只重建或只重新创建其中一个服务可能让 API 与 worker 使用不同版本。上文 `up --build -d` 命令会重建共享镜像并同时重新创建两个服务；若只修改 `BUSINESS_CODE_VERSION` 等运行时环境变量则无需重建镜像，但同样要一起重新创建 `business-api` 和 `business-worker`（例如使用 `up -d` 或同一 `up --build -d` 命令，不要只操作单个服务）。修改 `VCS_REF` 后若未重建并重新创建两个服务，OCI 标签、镜像内置回退值和运行中服务仍可能保留旧修订。

### 运行身份、持久卷属主与资源上限

业务后端镜像由 `business-api` 和 `business-worker` 共用，两者以固定的非 root 身份 `10001:10001`（`app` 用户和组）运行；`web` 使用 nginx-unprivileged 镜像内置的非 root 用户（uid 101）。固定值在 `server/Dockerfile.business` 中以 `groupadd --gid` 和 `useradd --uid` 显式声明，Compose 不覆盖 `user:`，因此 API 与 worker 不会使用不同身份。不要改回 `useradd --system` 动态分配：系统 UID 取决于基础镜像和已安装的软件包，重建镜像后可能变化，导致持久卷中的 SQLite 数据库、WAL 文件和文档突然不可写。此前动态分配构建的镜像实例实测为 `999:999`（2026-12-15 构建的 `graphiti-business-api:local` 及其运行容器）。

首次挂载空命名卷时，Docker 默认用镜像内的 `/data` 初始化该卷。已有数据的卷、恢复的备份和 bind mount 需要检查属主。属主不匹配时，API/worker 可能无法打开 SQLite 或写入文档。下面的升级步骤适用于已有 API 和 worker 容器且两者使用同一个命名卷的部署。先定位实际挂载的卷，确认有可用的备份，再离线修复属主。

```sh
set -eu
image=graphiti-business-backend:local
compose() {
  docker compose -p graphiti-business \
    --env-file "$HOME/.config/graphiti/.env.business" \
    -f docker-compose.business.yml "$@"
}

# 1. 核对两个服务的 /data 指向同一命名卷，并准备新镜像。
mount_name='{{range .Mounts}}{{if and (eq .Destination "/data") (eq .Type "volume")}}{{.Name}}{{end}}{{end}}'
volume="$(docker container inspect --format "$mount_name" "$(compose ps --all --quiet business-api)")"
worker_volume="$(docker container inspect --format "$mount_name" "$(compose ps --all --quiet business-worker)")"
test -n "$volume" && test "$volume" = "$worker_volume" || exit 1
compose build business-api business-worker

# 2. 停止两个写者（web 不写 /data）。绝不能在写入过程中改属主。
compose stop business-worker business-api

# 3. 先备份。归档完整写入后才移除 .partial 后缀。
backup_dir="$HOME/backups/graphiti-business"
mkdir -p -m 700 "$backup_dir"
docker run --rm --network none --user 0:0 \
  --mount "type=volume,src=$volume,dst=/data,readonly,volume-nocopy" \
  --mount "type=bind,src=$backup_dir,dst=/backup" \
  --entrypoint sh "$image" -ec \
  'umask 077
   archive="$(mktemp "/backup/business_data-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX.tgz.partial")"
   tar -C /data -czf "$archive" .
   tar -tzf "$archive" >/dev/null
   mv "$archive" "${archive%.partial}"'

# 4. 只读检查属主（root 用于读取可能受限的文件）。
docker run --rm --network none --user 0:0 \
  --mount "type=volume,src=$volume,dst=/data,readonly,volume-nocopy" \
  --entrypoint sh "$image" -ec '
    stat -c "%u:%g %A %n" /data /data/documents 2>/dev/null || true
    [ ! -e /data/business.db ] || stat -c "%u:%g %A %n" /data/business.db
    find /data \( ! -uid 10001 -o ! -gid 10001 \) -printf "%U:%G %p\n" | head -n 20
  '

# 5. 仅在检查发现不一致且备份完成后显式修复；-R 只作用于该卷。
docker run --rm --network none --user 0:0 \
  --mount "type=volume,src=$volume,dst=/data,volume-nocopy" \
  --entrypoint sh "$image" -ec 'chown -R 10001:10001 /data'

# 6. 使用新镜像重新创建服务并等待就绪。
compose up -d --wait
```

使用用户指定的 bind mount 时，把宿主目录（例如 `/srv/graphiti-data`）挂到 `/data`，停服后检查并修复该目录：`stat -c '%u:%g %n' /srv/graphiti-data`，必要时 `sudo chown -R 10001:10001 /srv/graphiti-data`。不要对共享目录、家目录或不属于本部署的路径执行递归 chown。备份恢复后同样先检查归档解出的属主（tar 可能保留旧数字 UID 或 root），再在启动前修复。

Neo4j 使用独立的 `neo4j_data` 卷保存数据库，并使用独立的 `neo4j_logs` 卷保存运行日志；两者都不能套用 10001 的属主修复：固定镜像的 entrypoint 以 root 启动、准备 `/data` 和 `/logs`，再切换到 uid `7474` 运行 JVM。恢复后只需确认对应卷可写；不要把 `neo4j_data` 改成 `10001`。`neo4j_logs` 只含运行日志，不是业务数据，默认不纳入业务备份。

不在容器启动时自动执行 `chown -R`：API/worker 以非 root 运行且 `cap_drop: ALL`、根文件系统只读，本就没有 chown 权限；自动修复还会掩盖错误的挂载或恢复流程，拖慢启动，并可能递归改变 bind mount 中宿主文件的属主。属主修复必须是部署方的显式离线操作。

### 业务 SQLite 快照恢复与队列重放演练

`scripts/business_recovery_drill.py` 提供可重复的隔离演练，只使用临时目录中的合成中性数据。恢复 worker 无需部署凭据或数据卷，也不会构造模型或图客户端。演练按停写快照流程（关闭全部写者 → WAL checkpoint → `.partial` 归档、校验后改名）备份一份 `/data` 形状的源目录，再恢复到另一个空目录，并要求：

- 每个 SQLite 文件通过 `PRAGMA integrity_check`，恢复文件清单与源目录 SHA-256 清单完全一致；
- 归档在 `.partial` 阶段即按源清单校验成员类型与每个常规文件的数据哈希，只有通过后才改名发布；恢复只接受常规文件/目录，拒绝链接、设备、绝对路径和 `..` 成员，并向已校验的空目标逐个写成员（不调用 `extractall`），被拒绝的归档不会留下部分文件；
- 内部恢复阶段只接受演练工作区（私有权限、固定子目录与 facts/evidence 文件名），并在打开任何 SQLite 之前核对演练标识、源目录清单和恢复目录清单；
- 新进程中的 worker 使用从恢复 SQLite 加载的真实用户存储重新授权排队任务（不使用合成夹具旁路）；被撤销的账号和缺少账号身份的任务会被拒绝（fail closed）；
- 新进程中的 worker 回收一条已持久化最终结果、租约过期的生成任务，直接使用已存结果完成，不重新调用模型、不重复样本，并保持 attempt、阶段和结果不变；
- 同一新进程对账一条已成功但未对账的终态任务；再次领取和第二次重放均为空操作；
- 文档原件、保留归档和持久摄取状态数据库的见证记录在恢复后可读且与源一致；
- 演练结束后源目录逐字节不变。

从已提交的源码构建开发镜像，以免带入本地配置。演练容器不接入网络或挂载业务卷。CI 通过 `server/tests/test_business_recovery_drill.py` 运行同一演练。

```sh
git archive HEAD | docker build -f Dockerfile.dev -t graphiti-recovery-drill -
docker run --rm --network none -e GRAPHITI_TELEMETRY_ENABLED=false \
  graphiti-recovery-drill /opt/server-venv/bin/python scripts/business_recovery_drill.py

docker run --rm --network none -e GRAPHITI_TELEMETRY_ENABLED=false \
  graphiti-recovery-drill /opt/server-venv/bin/python -m pytest \
  server/tests/test_business_recovery_drill.py -q
```

该演练证明单节点 SQLite 停写快照、恢复到空目录、生成终态恢复/队列重放与幂等性，不是生产备份恢复验收：它不覆盖 Neo4j `neo4j_data` 的配对恢复与图就绪、真实语料和卷属主、归档加密与异地保留、目标环境密钥注入，也不替代多副本验证或业务签字。Neo4j `/data` 的隔离快照/恢复仍需在可用的目标或隔离 Docker 环境中验证见证节点、重启和健康检查。

生产 Compose 为 `business-api`、`business-worker`、`web` 和 `neo4j` 设置 pids cgroup 上限（分别为 512、1024、256、2048）和 json-file 日志轮转（每文件 10 MiB、保留 3 个，即每容器最多约 30 MiB）。pids 值是在实测或配置上限之上的余量：API 是单个 uvicorn 进程加请求线程池和有界 PDF 解析线程；worker 允许 16 个并发任务，另有页增强和 ONNX 嵌入线程；Neo4j JVM 观测为 66 个线程，2048 为查询和网络线程池留出约 30 倍余量。pids cgroup 同时统计线程，不能按“进程数”设置得过小。Compose 会把服务级 `pids_limit` 归一化到 `deploy.resources.limits.pids`，同一服务同时设置两者且值不同会被拒绝，因此这里只使用 `deploy` 形式。

Neo4j 容器的 cgroup 内存上限保持 4 GiB，并显式设置 JVM 内存：heap 初始值与最大值默认均为 `2G`，page cache 默认 `512M`。该组合来自固定镜像内的 `neo4j-admin server memory-recommendation --memory=4g`，即 2G heap、512M page cache，另留约 1.5 GiB 给 JVM 元空间、代码缓存、线程栈、直接缓冲、Lucene/Netty native 内存和操作系统。`BUSINESS_NEO4J_HEAP_SIZE` 与 `BUSINESS_NEO4J_PAGE_CACHE_SIZE` 可覆盖这两个值；覆盖时必须保持 heap + page cache 不超过 3G（至少给非 heap 部分留 1 GiB），需要更多内存时先提高 Compose 的 4G 上限并重新评估 pids/宿主机容量。修改后必须重建 `neo4j` 服务；不要把宿主机空闲内存当作容器 cgroup 内的可借用余量。

日志轮转只约束 Docker 的 json-file 驱动（stdout/stderr）。Neo4j 在容器内 `/logs` 写出的 debug、http、query、security、neo4j 与 gc 日志由独立的 log4j appender 约束：固定镜像默认每文件 20 MiB，debug/query/security/neo4j.log 各保留 7 个历史文件，http.log 保留 5 个，GC 日志由 `BUSINESS_NEO4J_GC_LOG_MAX_SIZE`（默认 `20M`）和 `BUSINESS_NEO4J_GC_LOG_KEEP_NUMBER`（默认 `5`）控制；按默认值估算稳态上限约 880 MiB，而不是无界增长。`/logs` 挂载到独立的 `neo4j_logs` 命名卷，容器重建后仍保留，便于排障、归档和按策略清理；它不是业务数据，不纳入 `business_data`/`neo4j_data` 的业务备份范围，`docker compose down -v` 会删除它。部署方应按自己的保留策略归档或清理，例如确认策略后执行 `compose exec -T neo4j sh -c 'find /logs -type f -name "*.log.*" -mtime +14 -delete'`（该模式只匹配轮转文件，不删除当前活动日志）。Neo4j 查询日志可能含查询文本和参数，读取、归档或转发时按敏感运行信息处理。`web`、`business-api` 和 `business-worker` 的根文件系统只读，其 `/tmp` 为有界 tmpfs；Neo4j 不在此范围。

Neo4j 保留原有的 `no-new-privileges`，并新增有界日志和 pids 上限，但没有加入 `cap_drop: ALL` 或 `read_only: true`。固定镜像的 entrypoint 以 root 启动，递归准备 `/data`、`/logs` 和 `NEO4J_HOME`，再通过 `su-exec` 切换为 uid `7474`；`cap_drop: ALL` 会移除其启动所需的 CHOWN、SETUID、SETGID 等能力，`read_only` 还需要为 `/logs`、运行目录和 `/tmp` 提供可写挂载并验证重启。未在隔离 smoke 中证实前，这些调整可能让数据库目录不可写或以错误身份运行，因此不采用。后续若要继续硬化，应在独立 Compose 项目、匿名数据卷、合成凭据、无宿主机端口和 `GRAPHITI_TELEMETRY_ENABLED=false` 下启动 Neo4j，验证健康检查、写入、重启和恢复后再修改。

网络按访问需求拆分为 `application`、`provider_egress` 和内部 `graph`。`application` 与 `provider_egress` 都是普通桥接网络，不是 `internal`；`graph` 设置为 `internal: true`，只承载 API、worker 与 Neo4j 的内部通信。`web` 加入 `application`。`business-api` 加入 `application` 和 `graph`，因此在默认 Docker 桥接配置下具备出站能力；配置外部模型时，API 在检索查询向量、直接单页增强 API 和教师评分等请求路径也会调用外部嵌入、LLM 或视觉服务。`business-worker` 加入 `provider_egress` 和 `graph`，不加入 `application`，通过 `provider_egress` 访问外部模型服务。`neo4j` 只加入内部 `graph`，没有 `application` 或 `provider_egress` 的默认出口，也不发布宿主机端口或使用 host 网络。

Compose 只通过服务是否加入非 internal 网络提供默认出站能力，并未按目的地址、域名或端口做限制，也不是只允许 worker 访问外部模型。部署方仍须在宿主机防火墙、代理或网络策略中限制未授权的入站访问，并按提供方地址、端口及组织策略放行或收紧 API、worker 所需的出站 HTTPS（同时考虑 `web` 所在的 `application` 网络）；需要代理时应配置转发规则和 DNS，禁止绕过代理的直连出口，不得为了模型访问而公开 Neo4j。

`business-worker` 在 `depends_on` 中同时要求 `neo4j` 和 `business-api` 达到 `service_healthy`，`business-api` 也要求 `neo4j` 健康。因此在受支持的 `docker compose up` 冷启动顺序中，Neo4j 先健康，API 完成启动与自身 schema 初始化并通过健康检查后，worker 才启动。这是 Compose 的启动编排。

业务 API 与 worker 的 `/healthcheck` 保持未认证进程存活契约（进程存活时返回 200）。`/readyz` 是未认证的限定时间就绪检查：执行轻量 SQLite 查询，并按 `DB_BACKEND` 对已配置的 Neo4j 或 FalkorDB 执行只读 `RETURN 1 AS ok` 查询；不调用外部 LLM/嵌入服务，失败时仅返回组件状态而不暴露异常、路径、主机、图名或凭据细节。Neo4j 后端报告 `checks.neo4j`，FalkorDB 后端报告 `checks.falkordb` 且 `checks.neo4j` 为 `not_configured`；未配置为 Neo4j 后端时不要求 Neo4j。依赖探活结果按 SQLite 路径、后端口与连接配置在进程内短暂缓存（当前 1 秒），成功和失败均受 TTL 限制，到期或配置变化后重新探活；并发请求共享同一次依赖探活，避免健康检查请求堆积在探活 gate 上。worker 的 `/readyz` 还要求所有槽位的实际循环心跳在有效期内：空闲轮询、可重试 SQLite 退避、认领/对账以及长时间任务租约续期期间都会更新心跳，避免正常空闲或长任务被误判为不就绪。共享业务镜像的 `HEALTHCHECK` 使用 `graph_service.business.health_probe`，根据容器入口探测 API 的 `127.0.0.1:8000/readyz` 或 worker 的 `127.0.0.1:8081/readyz`，因此脱离 Compose 单独运行 worker 时也使用同一就绪语义；开发与生产 Compose 的 `business-api` 和 `business-worker` 探针同样探测 `/readyz`，worker 的健康端口仍只绑定容器内回环地址，不发布宿主机端口。`/api/v1/health` 需要 bearer 会话，并检查业务 SQLite 连接就绪状态。

代码侧并非完全没有保护：`BusinessRepository.initialize()` 与 `SQLiteJobQueue._initialize()` 等 schema 初始化在 `BEGIN IMMEDIATE` 事务内执行，队列与身份存储启用 WAL、`busy_timeout` 和锁冲突重试。`server/tests/test_business_concurrent_startup.py` 覆盖单节点 API 与 worker 并发冷启动及旧库迁移，属于单节点启动回归，不是多副本并发迁移或生产容灾验证。各模块仍各自执行建表或局部迁移（仓储、队列、身份、文档、来源策略等），没有覆盖全部模块的统一迁移协调器、全局迁移锁或跨模块版本编排；生产备份恢复、故障切换、多副本并发迁移和容灾演练均未完成。因此不能把该单节点回归等同于多副本安全或生产容灾能力，也不应只依赖 Compose 顺序；后续仍需统一迁移管理并补做生产恢复与并发验证。

开发与业务 Compose 的 Neo4j 健康检查都使用镜像内已有的 `wget` 和 `jq`，在容器内解析 `NEO4J_AUTH` 认证后向 `http://localhost:7474/db/neo4j/tx/commit` 提交只读 `RETURN 1 AS ok` 查询，并同时校验 HTTP 请求成功、响应 `errors` 为空、列名和结果行符合预期；不启动 `cypher-shell` JVM，也不把端口连通或首页 200 当作健康。认证信息写入权限受限的临时 `wget` 配置并在退出时清理，不进入命令行参数或健康日志；容器变量在 Compose 中转义，避免被宿主环境插值误读。两项检查均设置 `interval: 10s`、`timeout: 5s`、`retries: 12`、`start_period: 30s`，不安装依赖，也不改变现有端口绑定、网络隔离或对外暴露。

业务与开发镜像使用多架构 manifest digest 固定 `python:3.12-slim`、`ghcr.io/astral-sh/uv:0.13.15`、`node:22-alpine`、`nginxinc/nginx-unprivileged:1.27-alpine`、`neo4j:5.26-community` 和 `falkordb/falkordb:latest`，并保留原 tag 供辨认。更新时用 `docker buildx imagetools inspect` 确认 digest 同时包含 linux/amd64 和 linux/arm64，再同步替换各处引用。

业务 CI 运行 `scripts/check_business_container_smoke.sh`：先由 `scripts/check_business_image_pins.py` 校验 Compose `image:`、Dockerfile `FROM`（含 `--platform` 参数）与 `COPY --from` 外部镜像引用都带完整 `@sha256:` digest，同时允许指向先前构建阶段的别名或序号以及本地构建的 `graphiti-business-*:local`；随后检查两种架构的 manifest，以及 Neo4j 健康检查所需的 `wget`、`jq`、`base64`、`mktemp`、`tr` 和 nginx 所需的 `wget`。脚本用合成凭据和匿名数据卷，在独立 Compose 项目的内部 `graph` 网络中启动 Neo4j，等待实际健康检查通过。该步骤只运行 Neo4j，运行器为 linux/amd64，无宿主机端口和部署环境文件，并需要支持 `!override` 的 Docker Compose 2.24.4+。`scripts/check_business_upload_proxy_smoke.sh` 在固定 nginx 镜像中校验 `frontend/nginx.conf` 语法，并用缩小上限的同一配置和本地上游验证 multipart 余量、其他路由上限、413 拒绝与流式转发；只发送合成字节，不发布端口，也不需要外部网络。`scripts/check_business_nginx_security_headers.sh` 用同一 nginx 镜像渲染真实配置和合成 SPA 产物，对 SPA 导航、深链接、静态资源缺失、API 成功/错误、nginx 502 与 413 响应逐一断言安全头恰好一份，并确认 API 自带的 `Cache-Control`、`WWW-Authenticate`、`Content-Disposition` 与 bearer 转发未被改写或重复；同样只使用合成上游与临时文件，不发布端口、不使用真实凭据或外部网络。`scripts/check_business_real_ip_smoke.sh` 在同一 nginx 镜像和共享回环命名空间中验证：默认不信任转发头时直连客户端保持区分；经本地外层测试代理后默认退化为共用代理地址；只信任实际代理地址后恢复客户端区分且客户端伪造的转发头无效；信任无关地址不会生效。它不创建地址池、不发布端口，也不使用真实服务、凭据或外部网络；真实部署中的 Docker 端口发布/NAT 可能改变代理看到的来源，操作员必须以实际观测地址配置信任。业务 CI 还以 build-only 方式构建 `server/Dockerfile.business` 的生产后端镜像和 `frontend/Dockerfile` 的最终 web 运行镜像（不推送），并运行该 real-IP smoke；完整生产拓扑冒烟仍是可选步骤。

### 本地生产拓扑冒烟

`scripts/check_business_production_topology_smoke.sh` 是 9.11/9.12 的可重复本地验证切片，不属于默认 CI。它用 `git archive` 只取当前提交的 tracked 文件（Compose 定义同样从该归档读取，而不是工作区），按运行标签构建后端（带 `VCS_REF` 和 OCI revision 标签）与前端镜像，再以合成临时凭据、关闭遥测、显式已知空闲子网和无宿主机发布端口的方式启动完整 `docker-compose.business.yml` 拓扑；所有容器只加入本项目自己的 `application`、`provider_egress` 和内部 `graph` 网络，且每次 Docker 调用共用同一个已解析的端点。脚本等待 Neo4j、web、API、worker 的真实健康检查，从项目内部经 web/nginx 完成 bootstrap 管理员登录、合成 Markdown 文档登记与回读（原始文件 SHA-256、来源块、分块、元数据与范围一致），检查 `/data` 命名卷属主为 `10001:10001` 且不含明文凭据；移除 bootstrap 设置并强制重建 API/worker/web 后，验证旧会话、同一文档（含原始字节 SHA-256 复检）、重新登录和卷属主仍然有效；最后用一次性中性标记验证 `neo4j_data` 卷在 Neo4j 容器重建后仍持久。脚本还断言拓扑只含 `web`/`business-api`/`business-worker`/Neo4j，无 MCP、开发或测试服务、无源码 checkout 挂载、无宿主机端口，前后端镜像配置和历史不含凭据，worker 为非 root；镜像内容扫描以合成 canary 证明其会实际报错，并按 Compose 项目所有权标签和唯一镜像标签清理且检查无残留（Docker 查询失败也视为失败）。

2026-12-23 在单机 linux/amd64 上运行通过，测试修订为 `684b74e6a08a8f8686b8328deb401279fd479c26`。该主机缺少默认 `docker0` 网桥，因此仅对镜像构建使用 `BUSINESS_SMOKE_BUILD_NETWORK=host`；运行容器仍使用项目自有网络和显式已知空闲子网。该结果只证明本地生产 Compose 拓扑的构建、启动、健康、隔离、配置注入和命名卷跨重建持久化，不包含目标环境部署、数据备份恢复演练、真实模型调用或业务验收。

业务 API 使用用户名和密码登录，返回的 bearer 会话有时效且可通过退出登录、重置密码或停用用户撤销。角色和数据范围按数据库用户记录读取，不由静态访问令牌决定。登录失败请求按 15 分钟窗口限制为每个已验证来源地址最多 30 次、每个来源地址与规范化账号组合最多 10 次；不再设置仅按账号的全局桶，因此其他来源的失败无法锁定账号本身，成功登录只重置该来源与账号组合的失败计数。限速记录以摘要形式持久化在 SQLite 并设有行数上限；同一来源地址与规范化账号组合连续失败 3 次后，在 15 分钟硬阈值之前还会进入逐级延长的短冷却（从 5 秒起每次翻倍，最多 60 秒），冷却或硬阈值中的请求一律返回相同的固定 429 与 1–900 秒的准确数字 `Retry-After`，被拒绝的请求不会刷新冷却倒计时，成功登录清除该组合的失败计数与冷却。生产 Compose 仅信任前端容器转发的 `X-Real-IP`；`BUSINESS_TRUST_PROXY_HEADERS` 关闭时忽略该头并直接使用连接来源地址，其他转发头一律不读取。外层 TLS 代理的可信地址解析默认关闭，配置方法及未配置时的共享限速降级见“外层 TLS 代理与真实客户端地址”；启用时只应信任已配置的代理网段并由前端代理正确解析客户端地址。worker 任务并发数由 `BUSINESS_WORKER_CONCURRENCY` 配置，默认 4，范围为 1-16；单个批量页增强任务的页级并发数由 `BUSINESS_PAGE_ENRICHMENT_CONCURRENCY` 配置，默认 2，范围为 1-4。文档登记与解析在 API 请求内同步执行，每个 API 进程固定最多同时处理 1 个登记/解析请求（不新增操作员配置项）；直接单页增强与教师评分的同步模型调用由 `BUSINESS_MODEL_CALL_*` 的全局/账号并发与账号窗口准入限制，超限固定脱敏拒绝而不是排队：路由按有界分块暂存到 `BUSINESS_STORAGE_PATH` 下的隐藏临时文件，增量计算 SHA-256，在 512 MiB 上限内原子发布暂存文件，并在返回响应前将文档清单与分块写入 SQLite；PDF、DOCX、DOC 使用文件路径解析，解析、分块与文档保存移入受限工作线程。TXT、HTML、Markdown 及仅支持字节接口的自定义适配器仍需在受限工作线程内将文件内容读入内存（受单文件上限约束）。ASGI 请求体门禁位于上传准入之外，已声明超限请求在鉴权与准入前固定返回 413；认证/授权中间件位于准入之外，未认证或无登记角色请求在读取或暂存 multipart 前返回 401/403；登记准入中间件在 FastAPI/Starlette 于路由前解析 multipart（超过 1 MiB 暂存到生产 API 的 600 MiB `/tmp`）之前获取每进程 1 个并发信号量，等待有界，无槽位时固定返回 429 与 `Retry-After` 而不读取请求体；准入槽位在解析、保存、错误或取消后释放。该 1 并发准入与 513 MiB 整请求上限仅按单个 API 进程的 600 MiB `/tmp` 契约约束，不构成多进程、聚合或其他临时文件的容量保证。web 代理只在文档登记路由（`POST /api/v1/documents`）将整请求上限提高到 513 MiB（512 MiB 文件加上 multipart 边界、字段头与元数据余量），并以 `proxy_request_buffering off` 流式转发到 API，不再先写入 web 容器的 600 MiB `/tmp`；其他 API 路由保持 512 MiB 整请求上限。`web`、`business-api` 和 `business-worker` 使用非 root 镜像并设置 `read_only: true` 根文件系统；API 与 worker 可写的是 `/data` 持久卷，三者均可写各自的 `/tmp` tmpfs。Neo4j 服务未设置 `read_only: true`，不能被笼统包含在“只读根文件系统”范围内。生产环境镜像、Compose 配置与开发热重载配置分离。

### 外层 TLS 代理与真实客户端地址

生产 web 容器以 HTTP 监听，TLS 由外层反向代理终止；证书、HSTS 和允许来源由该代理负责。`business-api` 不发布宿主机端口，只在内部 `application` 网络可达；Compose 显式设置 `BUSINESS_TRUST_PROXY_HEADERS=true`，API 只读取前端覆盖后的单一 `X-Real-IP`，不把 `X-Forwarded-For` 或 `X-Forwarded-Proto` 作为信任依据。生产镜像与开发 Compose 的 uvicorn 入口都显式传入 `--no-proxy-headers`，关闭服务器层对被信任对端转发头的解析；应用层仍是唯一信任边界，容器监听地址保持 `0.0.0.0`。

默认不信任任何转发头：`frontend/trusted-proxies.conf` 只有注释，web 的 `$remote_addr` 就是直接 TCP 对端。直连 web 时各客户端地址保持区分；若外层代理后仍保持默认，web 看到的对端是外层代理，所有客户端在登录限速中共用同一来源地址。Docker 端口发布/NAT 还可能把该来源改写成网桥或网关地址，因此这是已知降级行为，不能把“登录都来自同一个地址”误判为客户端行为。

需要在外层 TLS 代理后恢复客户端区分时必须显式 opt-in：

1. 在仓库外创建部署自有的 nginx 片段（例如 `/etc/graphiti/trusted-proxies.conf`），只列出外层代理在 web 容器看来实际使用的地址或窄 CIDR，并启用递归解析：

   ```nginx
   set_real_ip_from <实际外层代理地址或窄 CIDR>;
   real_ip_header X-Forwarded-For;
   real_ip_recursive on;
   ```

2. 在 `$HOME/.config/graphiti/.env.business` 设置 `BUSINESS_TRUSTED_PROXIES_FILE=/etc/graphiti/trusted-proxies.conf`，再重新创建 web 服务。该值会作为 web 容器的宿主 bind mount 源，必须是已存在的可读普通文件的绝对路径；相对路径由 Compose 按项目目录解析，不要使用。Compose 设置 `create_host_path: false`，路径缺失时 `up` 直接报出该路径，而不是创建同名目录；设置后可先运行 `bash scripts/check_business_trusted_proxies.sh` 校验（未设置或留空时通过并提示使用默认片段）。

web 以只读方式挂载该文件到 `/etc/nginx/snippets/trusted-proxies.conf`；未设置或留空时挂载仓库内只有注释的默认文件。不要列出 `0.0.0.0/0`、客户端网段或同时包含不可信容器的共享网桥：被列出的来源可以断言转发头。若链路上有多层可信代理，每一层都要单独列出。修改后应执行 `nginx -t` 并检查实际 `X-Real-IP`，而不是只按代理主机的地址推断。

本次不向 API 传递客户端提供的 `X-Forwarded-For` 链或 `X-Forwarded-Proto`：web 代理显式清空这两个头，只保留解析后的单一 `X-Real-IP`；TLS 边界在外层代理，应用不消费 scheme。如果将来需要原始 scheme，必须像真实地址一样只从已列出的可信 hop 推导，不能让任意请求头决定。开发栈的 Vite 代理直接设置 `X-Real-IP`，不使用该生产 nginx 片段。

### 队列可观测性与告警边界

`GET /api/v1/jobs/queue-depth`（`system_admin`/`data_admin`）在活动深度、调用者活动数与配置上限之外返回：`oldest_claimable_waiting_age_seconds`（最老可领取等待时长，秒，浮点；`null` 表示观测时刻没有可领取的 queued/retry_wait 任务）、`expired_running_leases`（`lease_expires_at <= now` 的 running 任务数）和 `unreconciled_terminal`（`domain_reconciled = 0` 的终态任务数，不解析 payload）。这些是只读监控信号，不含任务、用户、范围或错误标识；接口和部署都不提供告警路由、阈值配置、指标导出或生产 SLA。运维应按自己的部署基线消费这些信号，例如：

- 最老可领取等待时长持续上升或明显超过日常峰值：先判断是积压（可领取等待多）还是 worker 不再领取；积压时结合 `active` 与配置上限，worker 存活时检查其日志和并发。
- `expired_running_leases` 持续大于 0：worker 崩溃、重启或被杀死后租约未续期；检查 worker 进程、重启次数与日志。
- `unreconciled_terminal` 持续不降：终态对账补偿停滞；检查 worker 的对账循环、文档/任务状态和 `domain_reconciled=0` 的损坏行。

当前没有内置的指标导出、告警路由、值班通知、SLO/SLA，也没有生产备份恢复、数据删除或密钥轮换演练（隔离 SQLite 恢复与队列重放演练见下文，不等于生产演练）；单节点 SQLite 队列的监控不代表多副本恢复或容灾已验收。

## 运维操作手册（TODO 9.8 已实现切片）

本节只整理当前检出代码、`docker-compose.business.yml` 和已入库脚本支持的运维步骤，作为上文各节的现场操作索引；不引入新运行时能力，也不代表目标环境部署、真实模型调用或生产备份恢复已执行或验收。除特别注明外，命令在仓库根目录的宿主机 shell 运行，只调用 Docker/Compose、已有脚本或容器内进程；项目 Python 检查和测试不在宿主机直接运行。以下示例假设新部署使用项目名 `graphiti-business` 和仓库外受保护文件 `$HOME/.config/graphiti/.env.business`；已有部署必须沿用原项目名、卷和 env 文件，不要为了套用示例改项目名、重建或删除数据卷。先在当前 shell 定义：

```sh
set -eu
BUSINESS_ENV="$HOME/.config/graphiti/.env.business"
compose() {
  docker compose -p graphiti-business --env-file "$BUSINESS_ENV" \
    -f docker-compose.business.yml "$@"
}
```

### 部署与配置核对

1. 核对 `BUSINESS_ENV` 在仓库外、权限 `600`，且不纳入版本控制或镜像构建上下文。首次启动必须设置 `NEO4J_PASSWORD` 与 `LLM_API_KEY`（Compose 在缺失或为空时拒绝渲染），并设置 bootstrap 管理员变量（见下一节）；模型调用还需要非空 `LLM_MODEL_ID`。正式导出要求解析后的代码版本非空且不为 `unknown`：优先读取运行时 `BUSINESS_CODE_VERSION`，未设置或为空时回退到镜像内置 `VCS_REF`；两者均缺失、为空或为 `unknown` 时预览只给出 warning，正式导出返回 HTTP 422。
2. 运行不读取真实部署凭据的合成配置检查：
   ```sh
   bash scripts/check_business_compose_config.sh
   ```
   该脚本仅使用临时合成值校验 Compose dotenv 引号与插值、API/worker 共用后端镜像和 `business_data` 卷、日志轮转与 pids 上限、默认代理信任 snippet 挂载（含 `create_host_path: false` 与路径预检的接受/拒绝分支）、开发测试覆盖，以及未编辑的 `.env.business.example` 在 `LLM_API_KEY` 为空时拒绝渲染。它需要 Docker/Compose 插件（含 `!override`/`!reset` 语法支持；容器 smoke 文档记录为 Compose 2.24.4+），不验证真实部署 env、外部网络或 Neo4j 状态。
3. 对真实部署 env 只做静默插值检查，避免把完整渲染结果中的秘密打印到终端或工单：
   ```sh
   compose config --quiet
   ```
   该命令只检查 Compose 可展开、必填变量存在，不代表目标环境可用；需要人工查看渲染结果时应重定向到仓库外权限 `600` 的临时文件并及时删除，也不要转发包含完整 env 的 `docker inspect` 输出。
   若设置了 `BUSINESS_TRUSTED_PROXIES_FILE`，再用同一值运行路径预检（未设置或留空时直接通过）：
   ```sh
   BUSINESS_TRUSTED_PROXIES_FILE=/etc/graphiti/trusted-proxies.conf \
     bash scripts/check_business_trusted_proxies.sh
   ```
   该预检拒绝相对路径、缺失路径、目录和不可读文件；`compose up` 也会因 `create_host_path: false` 在路径缺失时报出该路径，而不是创建同名目录。
4. 按变更类型重建：
   - 首次构建或修改 `VCS_REF`/镜像内源码：`compose up --build -d`。`VCS_REF` 是构建参数，写入镜像内置回退值和 `org.opencontainers.image.revision` 标签，不是源码来源证明；必须重建共享后端镜像并同时重新创建 `business-api` 与 `business-worker`，不能只操作其中一个。
   - 修改运行时 env（模型端点/密钥、并发、bootstrap、`BUSINESS_CODE_VERSION` 等）：`compose up -d --wait`（若当前 Compose 不支持 `--wait`，用 `compose up -d` 后按“健康检查与日志诊断”检查）。模型相关变量同时进入 API 和 worker，必须一起更新；修改 `BUSINESS_TRUSTED_PROXIES_FILE` 还需重新创建 `web`。
   - 启动或重建后用 `compose ps` 检查状态；四个长运行服务的期望健康状态为 `healthy`。新部署使用 `-p graphiti-business`；已有部署升级必须保留原项目名和卷，旧部署若仍与开发或参考栈同名，先按“部署环境”备份并规划隔离迁移，不要直接改名或删卷。
5. 可选本地拓扑冒烟：`scripts/check_business_production_topology_smoke.sh` 从已提交的干净 tracked checkout 构建每轮镜像，使用合成凭据和项目自有网络启动完整生产 Compose，检查真实健康、隔离、web/nginx 认证往返、命名卷跨重建持久化和清理；需要 Docker/Compose、干净 tracked 工作树以及拉取基础镜像/构建网络（宿主缺少默认 `docker0` 网桥时可设 `BUSINESS_SMOKE_BUILD_NETWORK=host`）。它不发布宿主端口、不调用真实模型，也不属于默认 CI；此前本地通过记录见“本地生产拓扑冒烟”，不覆盖目标环境或备份恢复验收。

### 首位管理员（bootstrap）创建与移除

前提：`NEO4J_PASSWORD` 非空；首次启动用户数据库为空；用户名 3–64 字符且不含控制或格式字符；密码 12–1024 字符，不能使用已公开的 `replace-with-...` 前缀示例占位值（空用户表遇到该值会以固定错误拒绝且不创建账户；账户创建、密码修改与登录同样拒绝该值）。`BUSINESS_AUTH_BOOTSTRAP_USERNAME` 与 `BUSINESS_AUTH_BOOTSTRAP_PASSWORD` 必须成对设置或成对清空；只设置其中一个会启动失败（该检查先于“已有用户”判断）。

1. 在 `$BUSINESS_ENV` 临时设置唯一管理员用户名和高强度密码，首次启动或重建 API：
   ```sh
   compose up --build -d --wait
   ```
   已有用户数据库在两项成对配置时忽略这两个值；空用户数据库仅在用户表为空时创建首个 `system_admin`。
2. 通过 `http://<绑定地址>:${BUSINESS_WEB_PORT:-8080}/`（示例 env 为 `127.0.0.1`；经反向代理时使用其 HTTPS 地址）用该账号登录，确认能打开“系统设置 → 用户与角色”，或持 bearer 会话调用 `GET /api/v1/me` 与（仅 `system_admin`）`GET /api/v1/users` 核对角色和管理员记录。
3. 确认管理员已创建并可登录后，编辑 `$BUSINESS_ENV`，同时清空 `BUSINESS_AUTH_BOOTSTRAP_USERNAME` 和 `BUSINESS_AUTH_BOOTSTRAP_PASSWORD`（不要只清空一个），然后重建 API 并检查：
   ```sh
   compose up -d --wait
   ```
   清除后 API 以无 bootstrap 配置启动并从业务 SQLite 读取已有用户；`business-worker` 不接收这两个变量，不需要因此单独操作。后续账户变更使用“系统设置”的创建/停用、角色与范围、重置密码功能，不再通过 bootstrap 环境变量管理账户，也不要把真实密码写入 Git、工单或日志。

### 模型供应商配置与变更

当前没有模型供应商设置的 UI/API、按阶段路由或独立视觉/奖励模型。凭据只通过部署 env 注入：业务问题/think/答案生成、教师评分、页面视觉识别与 Graphiti 抽取共用 `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL_ID` 指向的单个 OpenAI 兼容模型；嵌入独立使用 `EMBEDDING_*`，未配置外部嵌入时使用缓存于 `/data/models` 的本地 FastEmbed 模型，`GRAPHITI_EMBEDDING_MODEL` 只用于本地后备模型，`EMBEDDING_DIM` 默认 4096。应用通过版本化 `secret-provider.v1` / `env-settings.v1` 边界（`server/graph_service/business/secret_provider.py`）读取上述凭据与 `NEO4J_PASSWORD`、bootstrap 密码；该边界无 vault/外部密钥库依赖。可选的 `BUSINESS_SECRET_ROTATION_ID` 是 1–64 字符的安全标识符（不能放凭据值），仅用于日志/快照标明一次手工轮换；启动日志只输出 provider 版本、该标签和进程内 revision，不输出凭据。日志消息和异常栈、API/校验错误详情、文档入图失败与导出 manifest 元数据都会按已配置凭据值脱敏，但正式跨进程密钥管理、自动轮换和密钥库集成仍需另行建设与演练。

前提与规则：

- 编辑 `$BUSINESS_ENV` 时按“环境变量引号与转义”处理 `$`、`#`、空格和引号；不要将密钥放入镜像、Git、任务载荷或日志。
- `LLM_MODEL_ID` 为空时，页增强、文档入图、生成和教师评分的入队/路由会返回固定 503；`LLM_BASE_URL` 可留空（解析为 `https://api.openai.com/v1`），否则必须是绝对 HTTP/HTTPS 端点，只能含规范主机、可选端口 1–65535 和可选路径，拒绝 userinfo、查询/片段、反斜杠、内部空白、控制字符和畸形主机/端口。非法配置会在页增强、文档入图或生成等入队前返回固定脱敏 503 `LLM provider configuration is invalid`，不写队列。
- 设置外部嵌入模型时必须同时提供 `EMBEDDING_MODEL_ID`、`EMBEDDING_API_KEY` 和 `EMBEDDING_BASE_URL`。图谱范围会固定嵌入端点、模型和向量维度；已有数据的范围不能直接更换嵌入配置，需使用新图谱范围或先完成尚未实现的数据迁移。
- 变更运行时模型配置：编辑 `$BUSINESS_ENV`，执行 `compose up -d --wait` 让 `business-api` 和 `business-worker` 一起加载新配置，再用 `compose ps` 和健康检查确认进程就绪。不要只重建其中一个后端服务。
- 队列影响：页增强、单轮生成与文档入图任务在入队时绑定规范化 base URL、模型 ID 和配置指纹（不保存密钥或其哈希），该绑定进入任务载荷和幂等/活动资源请求身份；相同请求在相同 provider 配置下重放同一任务，修改 provider 配置或请求字段返回 409，不会把旧任务重放到新端点。修改端点或模型后，旧的 queued/retry_wait 页增强、生成或文档入图任务会在调用模型或构造图客户端前以固定脱敏原因 `queued job provider configuration differs from current settings; re-enqueue the job` 失败，不自动重试，需修复配置后重新提交；同一有效目标与模型下更换 API key 不会使这些任务失效。升级前已入队且未记录 provider 字段（无法证明原 provider 配置）的历史文档入图任务在构造 Graphiti/提供方客户端或执行摄取前以固定脱敏不可验证原因失败，不自动重试；只有持久载荷明确记录 `base_url` 与 `model_id` 的历史任务在规范化 provider 指纹与当前设置一致时可兼容执行（同目标密钥轮换允许），端点或模型漂移按固定脱敏漂移原因失败。历史文档入图请求的幂等键/活动资源重放只承认持久任务载荷明确记录的 `base_url` 与 `model_id`（若还记录配置指纹则必须校验通过）：重算的规范化 provider 指纹必须与当前请求一致，且重算的历史请求哈希必须与持久 `request_hash` 一致，才可重放；完全未记录 provider 字段的历史任务（包括已完成任务）无法从持久数据证明原配置，一律返回 409，不用当前设置推断同配置。文档入图任务还固定来源快照、嵌入配置和抽取配置，嵌入/抽取配置漂移或冲突会在任务事件和文档诊断中返回固定错误码（如 `INGEST_EMBEDDING_CONFIG_CHANGED`、`INGEST_EMBEDDING_PROFILE_CONFLICT`、`INGEST_EXTRACTION_PROFILE_INVALID`）。
- 当前没有供应商连接测试、模型自检或配额查询；`/readyz` 不调用外部模型。配置是否可用只能在页面增强、入图、生成或教师评分的真实调用中观察；失败时依据任务事件、文档诊断和已脱敏日志定位，不要把 env 文件或完整容器配置发到工单。
- 抽取配置（实体/关系类型、端点映射、抽取指令）在“文档与图谱 → 抽取配置”按图谱范围管理，不是供应商凭据设置；范围开始入图后配置锁定，需在入图前配置或使用新图谱范围。
- 当前只支持手动编辑部署 env 后重建服务来更换密钥；可在重建时更新 `BUSINESS_SECRET_ROTATION_ID` 作为非敏感轮换标签，worker 进程内也提供 `rotate_credentials()` 显式切换注入的 Settings 供测试/受控调用使用，但没有密钥管理器集成、自动轮换、多进程热重载或完整密钥生命周期流程。修改 `NEO4J_PASSWORD` 环境变量不会改变已有 Neo4j 数据卷的密码，可能导致认证失败；现有卷的 Neo4j 密码轮换流程未实现/未验证，须另行规划。

### 数据与文档导入

前提：账号具备 `data_admin`、`data_preparer` 或 `system_admin` 角色，且对目标 `corpus_id` 和 `group_id` 有范围权限；管理员可跨范围。经 `GET /api/v1/documents/formats` 可读取当前支持的扩展名和单文件上限；当前实现支持 PDF、DOC、DOCX、TXT、MD、HTML、HTM，单文件代码上限 512 MiB（DOC 依赖镜像内 `antiword`）。未知扩展名返回 415；没有按来源/授权/数据类型设置的准入门槛，但 `corpus_id` 和 `group_id` 必填。

1. 在 Web 工作台进入“文档与图谱 → 登记文档”，填写语料库 ID、图谱范围以及可选的标题、作者、来源 URL、来源与权利说明、用途说明；分块参数可在入图前通过“分块预览/应用”核对。对应 API 为 `POST /api/v1/documents`（multipart，字段可放在表单或旧版查询参数，重复且冲突会 422）；`GET /api/v1/documents`、`GET /api/v1/documents/{document_id}` 和 `GET /api/v1/documents/formats` 分别用于列表、详情和格式查询。上传在 API 请求内同步解析并登记，解析完成后才返回文档记录；取消等待不保证服务器回滚已完成登记。相同 `(corpus_id, group_id, file_sha256)` 的重复登记返回 409 并给出已有文档 ID；相同字节可在不同范围独立登记。
2. PDF 登记后在文档详情查看逐页解析状态，或在入图前对“待 OCR/待识别”页提交页面视觉识别任务：UI 选择页面后提交，API 为 `POST /api/v1/documents/{document_id}/page-enrichment-jobs`，请求体 `{"page_numbers":[...]}`（1–500 个唯一正整数；UI 按每批最多 500 页提交），返回 202 和 `page_enrichment` 任务。该任务只在 `ingest_status=not_started` 时允许，要求 `LLM_MODEL_ID` 与有效 provider 配置；识别失败页可在图谱摄取前重新选择提交。直接单页同步接口 `POST /api/v1/documents/{document_id}/pages/{page_number}/enrich` 仍存在，但会占用同步模型调用准入配额，批量操作优先使用队列任务。已接受的图像/图表/图注描述可通过 `GET /api/v1/visual-descriptions` 按当前账号的语料/图谱范围与文档可见性过滤读取，支持文档、页码、kind 与分页筛选，返回有界区域、模型/版本、置信度与来源哈希。
3. 入图：在文档列表/详情点击“写入图谱”，或调用 `POST /api/v1/documents/{document_id}/ingest`（返回 202 和 `document_ingest` 任务，可带可选 `Idempotency-Key`，长度 ≤200；相同键或活动资源重放需请求与 provider 配置一致，不同请求或 provider 配置返回 409；历史文档入图请求仅在持久载荷记录 `base_url`/`model_id` 且其规范化 provider 指纹与当前请求一致、历史哈希匹配时可按键/活动资源兼容重放，完全未记录 provider 字段的历史任务包括已完成任务一律返回 409）。存在未完成视觉识别页时默认返回 409，必须在 UI 确认或在 API/查询参数显式设置 `allow_unresolved_pages=true`，此时只摄取当前已提取文本，未识别内容不纳入。文档没有可提取分块或来源结构不完整时分别返回 422/409。入图是异步任务，上传或入队成功不等于已入图谱；以任务 `succeeded` 且文档 `ingest_status=completed`、图谱检索返回来源校验通过为准。文档 `document_ingest` 终态失败会保留来源并释放为 `failed`，修复前置条件（凭据/模型响应/来源/嵌入及抽取配置等）后可在文档列表或工作台“重试写入图谱”；终态失败不会自动重提。
4. 当前没有批量目录导入/CLI 导入工具、文档删除执行 API（现有删除请求接口只登记待审核意向，见“角色门控审核与导出门禁”）或通用重解析/图谱替换流程；不要通过直接修改 SQLite 或 `/data` 卷文件绕过应用。导入数据的来源声明与版本随文档、来源块、分块、图谱证据和导出保留；更完整的解析/视觉边界见 `business_decisions.md` 0.5 和“尚未完成的运行与发布工作”。

### 队列与任务审核

队列为 `business.db` 中的单节点 SQLite 持久队列，任务类型包括 `document_ingest`、`page_enrichment` 和 `dataset_generation`，状态为 `queued`、`running`、`retry_wait`、`succeeded`、`failed`、`cancelled`。所有 `/api/v1/jobs` 路由需要 bearer 会话并按任务载荷中的图谱/语料范围过滤；不可见任务统一返回 404，`data_admin`/`system_admin` 可跨范围。字段、权限和取消语义的详细 v1 契约见[业务模块契约](business_module_contracts.md) 第 4 节。

- 查看任务：`GET /api/v1/jobs?status=<可重复>&job_type=<类型>&limit=<1-1000, 默认100>&offset=<非负整数, 默认0>`、`GET /api/v1/jobs/{job_id}`、`GET /api/v1/jobs/{job_id}/events?limit=<1-1000, 默认100>&before_event_id=<可选游标>`。列表响应保持数组并带 `X-Total-Count`/`X-Limit`/`X-Offset`/`X-Next-Offset`；事件响应保持数组并带 `X-Total-Count`/`X-Limit`/`X-Has-More`/`X-Next-Before-Event-Id`，默认返回最近窗口，`before_event_id` 向更早历史延续。UI 中“工作台”显示最近文档/任务和待处理计数，可打开“全部任务”分页查看更早任务并在截断时看到总数/窗口提示；“文档与图谱”显示文档行内进度、事件和入图失败诊断，事件面板可加载更早记录并提示截断；“数据生成 → 任务历史”可查看单轮生成任务详情；任务轮询不依赖长连接。`GET /api/v1/jobs/queue-depth` 仅 `data_admin`/`system_admin` 可用，返回聚合 `active`/`queued`/`running`/`retry_wait`、最老可领取等待时长、`expired_running_leases`、`unreconciled_terminal`、调用者活动数和配置上限；前端没有单独的管理员队列仪表盘，也没有告警或指标导出，解读方式见“队列可观测性与告警边界”。
- 取消任务：`POST /api/v1/jobs/{job_id}/cancel`（`data_admin`、`data_preparer`、`system_admin`，且需可见性）。`queued`/`retry_wait` 立即转 `cancelled`；过期运行租约同样立即取消；`running` 非最终阶段只设置 `cancellation_requested=true`，由 worker 在检查点或续租/进度/完成边界落实，响应可能仍为 `running`；`review`/`completed` 最终阶段会忽略取消请求并允许完成；终态任务重复取消不改变状态，但 ignored 请求会追加 `cancellation_ignored` 事件并返回 `cancellation_effective`/`cancellation_reason`。UI 仅在活动任务进度区提供取消按钮。
- 重试与终态处置：可重试错误按队列策略自动重试，默认最多 3 次尝试，429/5xx 等遵循 `Retry-After` 或退避（上限 60 秒）；确定性错误不自动重试。终态失败没有通用重提 API：`document_ingest` 按上一节在修复后重新提交，页面增强在文档详情重新选择待处理/失败页提交新任务，`dataset_generation` 的失败或取消任务不能复用，必须新建任务（同一任务再次生成会返回固定 409 要求新建任务）。已损坏的未对账终态行只记录 warning 并保持 `domain_reconciled=0`，仓库没有队列修复命令，不要直接改数据库。
- 任务诊断：文档入图失败查看文档诊断或任务事件 `detail`（固定 `error_code`、`failure_stage`、`retryable`、`error_summary`、`guidance`，不含原始提供方响应、文档正文或凭据）；模型鉴权失败、限流、空响应、非 JSON 等按指引处理。页增强/生成/文档入图的 provider 配置漂移或不可验证状态按上一节修复配置后重新入队。前端始终只显示本人可见任务；可查询 `/api/v1/jobs`（`limit` 最大 1000，按 `updated_at DESC, job_id DESC` 稳定排序，使用 `offset` 与 `X-Total-Count`/`X-Next-Offset` 访问更早记录）和单任务事件（`before_event_id` 与 `X-Has-More`/`X-Next-Before-Event-Id` 延续更早事件），隐藏任务不进入总数或偏移；未对账或历史损坏行仍应通过队列深度信号和 worker 日志排查。

### 健康检查与日志诊断

- 容器健康：API/worker 镜像的 `HEALTHCHECK` 和 Compose 健康检查调用 `python -m graph_service.business.health_probe`，分别探测 `http://127.0.0.1:8000/readyz`（API）与 `http://127.0.0.1:8081/readyz`（worker）；worker 健康端口只绑定容器内回环地址，不发布宿主机端口。`web` 镜像健康检查为容器内 `wget --spider http://127.0.0.1:8080/`；Neo4j 健康检查在容器内用镜像已有 `wget`/`jq` 以 `NEO4J_AUTH` 认证提交只读 `RETURN 1 AS ok` 查询（不把端口连通或首页 200 当作健康）。`GET /healthcheck` 只表示进程存活；`/readyz` 分别检查 SQLite 和按 `DB_BACKEND` 配置的 Neo4j 或 FalkorDB，worker 还要求全部槽位心跳在有效期内（心跳陈旧阈值 30 秒）；限时、失败时返回 503 和组件状态，不调用外部 LLM/嵌入服务。API 的 `/api/v1/health` 需要 bearer 会话并检查业务 SQLite 就绪。
- 常用检查命令：
  ```sh
  compose ps
  # 退出码 0 表示 ready，1 表示 not ready；不输出凭据
  compose exec -T business-api python -m graph_service.business.health_probe \
    --url http://127.0.0.1:8000/readyz
  compose exec -T business-worker python -m graph_service.business.health_probe \
    --url http://127.0.0.1:8081/readyz
  # 查看 200/503 JSON（worker 在对应容器中把端口换成 8081）
  compose exec -T business-api python - <<'PY'
  import urllib.error, urllib.request
  try:
      with urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=5) as response:
          print(response.status, response.read().decode())
  except urllib.error.HTTPError as error:
      print(error.code, error.read().decode())
  PY
  ```
- 日志：`compose logs --no-color --tail 100 business-api business-worker web neo4j`，或 `compose logs --no-color --since 10m -f business-worker`。四个服务的 stdout/stderr 使用 Docker json-file 轮转（每文件 10 MiB、保留 3 个，约 30 MiB/容器）；Neo4j 容器内 `/logs` 位于 `neo4j_logs` 卷，按镜像 log4j 配置和 GC 轮转设置有界保留（见“运行身份、持久卷属主与资源上限”），不纳入 `business_data`/`neo4j_data` 的业务备份，`docker compose down -v` 会删除该卷。需要保留排障证据时先归档再清理，例如 `compose exec -T neo4j sh -c 'find /logs -type f -name "*.log.*" -mtime +14 -delete'` 只删除轮转文件。容器日志可能包含文档/图谱范围 ID、任务 ID、错误类型/HTTP 状态和入图错误码；Neo4j 查询日志还可能含查询文本与参数。读取或转发日志时按敏感运行信息处理，不要把 env、完整 `docker inspect` 输出或带凭据的请求日志贴入工单。
- 常见故障定位：
  - `business-api` 反复重启/`/readyz` 不通过：先看 `compose logs business-api`。空用户数据库缺少 bootstrap、只设置一项 bootstrap、已公开的 `replace-with-...` 占位凭据、SQLite 文件或卷属主不可写、Neo4j 未就绪或凭据与现有卷不匹配、schema 初始化异常都可能在启动阶段失败；按“首位管理员（bootstrap）”或“运行身份、持久卷属主与资源上限”处理，不要在写入时改属主。`/readyz` 的 `checks.sqlite` 为 `unavailable` 时检查 `/data` 卷及日志；`checks.neo4j` 为 `unavailable` 时检查 Neo4j 健康/日志和 `NEO4J_PASSWORD`（占位值也会保持不可用）；`checks.falkordb` 为 `unavailable` 时检查 `FALKORDB_HOST`/`FALKORDB_PORT`/`FALKORDB_DATABASE` 与 FalkorDB 服务可达性；`checks.llm`/`checks.embedding` 为 `unavailable` 时核对 `LLM_*`/`EMBEDDING_*` 是否仍为模板占位值或缺少密钥与端点。
  - `business-worker` 不健康或任务不推进：worker 依赖 API 与 Neo4j 健康，且 `/readyz` 要求全部槽位心跳；查看 `compose logs business-worker`、`compose ps` 和 `GET /api/v1/jobs/queue-depth` 的 `expired_running_leases`/`unreconciled_terminal`/最老等待时长。重启 worker 后过期租约可被重新领取（受最大尝试次数限制），终态失败不会自动重提；不要通过手工编辑 SQLite 伪造租约或状态。
  - `web` 异常/502/413：检查 `compose logs web` 与 `compose exec -T business-api ... /readyz`；413 通常为文档登记超过代理/API 上限，按“上传大小与临时存储”检查；502/504 检查 API 健康与 nginx 上游日志。若 web 反复重启且 nginx 报 `include`/`trusted-proxies.conf` 错误，先核对 `BUSINESS_TRUSTED_PROXIES_FILE` 是否为已存在的可读普通文件绝对路径（运行 `bash scripts/check_business_trusted_proxies.sh`），路径缺失时 Compose 会直接报错而不是创建目录。需要核对 nginx 配置或响应头时在独立临时容器运行 `scripts/check_business_upload_proxy_smoke.sh`、`scripts/check_business_nginx_security_headers.sh` 或 `scripts/check_business_real_ip_smoke.sh`（仅合成上游/字节，不发布端口、不读取真实凭据；三项均属于业务 CI，均不代表目标部署）。
  - 文档/任务失败：按上一节查看任务事件、文档 `ingest_diagnostic` 和诊断指引；模型鉴权/限流/响应格式错误先核对部署 env 是否被错误重建或 key 是否失效，不要直接重试前跳过来源与嵌入配置检查。`scripts/check_business_compose_config.sh` 和 `scripts/check_business_container_smoke.sh` 可用于验证 Compose 合成配置、镜像 digest/多架构 manifest、镜像内工具和 Neo4j 健康探针（需要 Docker/Compose 与镜像访问，不读取真实部署 env、不替代目标环境检查）。
- 当前没有集中式日志服务、指标导出、告警路由、值班通知、SLO/SLA 或自动阈值；运维需自行消费容器日志和队列深度信号，不能把本节的探针当作生产监控完成。

### 恢复演练、文件快照与保留归档

- 隔离 SQLite 恢复与队列重放演练：使用已入库脚本，从已提交源码构建开发镜像以免带入本地配置；演练只用临时目录合成数据，不挂载业务卷、不接入网络、不构造模型或图客户端，验证停写快照（关闭写者→WAL checkpoint→`.partial` 归档校验→改名）、恢复到空目录的 `PRAGMA integrity_check` 与 SHA-256 清单、恢复后重新授权、过期生成租约回收并复用已持久化结果、终态对账及重复重放幂等，并确认源目录逐字节不变：
  ```sh
  git archive HEAD | docker build -f Dockerfile.dev -t graphiti-recovery-drill -
  docker run --rm --network none -e GRAPHITI_TELEMETRY_ENABLED=false \
    graphiti-recovery-drill /opt/server-venv/bin/python scripts/business_recovery_drill.py
  ```
  对应回归可运行 `docker run --rm --network none -e GRAPHITI_TELEMETRY_ENABLED=false graphiti-recovery-drill /opt/server-venv/bin/python -m pytest server/tests/test_business_recovery_drill.py -q`；脚本支持 `--keep` 和 `--json-out`（输出路径需可写）。该演练不等于生产备份恢复验收：不覆盖 Neo4j `neo4j_data` 配对恢复、真实语料/卷属主、归档加密与异地保留、目标环境密钥注入、多副本或业务签字。
- 现有文件级快照：仓库提供的 `business_data` 停止写者 tar 归档流程见“运行身份、持久卷属主与资源上限”的升级步骤（先核对 API/worker 挂载同一命名卷、停止两个写者、`.partial` 写入并校验后改名）。该步骤只备份 `business_data` 中的 SQLite、文档和持久状态文件，不备份 env 文件/密钥或 `neo4j_data`；`neo4j_logs` 也不在默认备份范围，仅在确有排障或审计需要时单独归档。仓库没有生产整栈恢复脚本，也没有 SQLite+文档+Neo4j 配对恢复/校验流程。恢复备份或迁移卷前仍须离线核对属主；Neo4j 数据卷需按独立 Neo4j 运维流程备份/恢复（未在目标环境验证），不要套用 `10001` 属主修复或把演练脚本直接用于生产卷。
- 定时保留与归档 CLI：`business-api` 启动时和每个 `BUSINESS_RETENTION_SWEEP_INTERVAL_SECONDS` 周期自动执行有界 sweep（导出 7 天到期内容清空 + `BusinessRetention.run`），分别记录失败并重试；它是唯一调度所有者，不会在 `business-worker` 重复调度，支持 worker 重启和多 worker 副本并发读写 SQLite。`python -m graph_service.business.retention` 仍提供 `plan`（只读、报告预计归档/清理，不创建或迁移数据库）、`run`（按显式截止时间和有界批次归档并清理过期/撤销会话、已对账终态任务旧事件、已对账终态任务行/载荷/结果/幂等别名、已归档导出 manifest）、`archive-audit`（只读复制含完整哈希链字段的有界审计前缀，不清理审计）、`read` 和 `restore --archive-id`（恢复终态任务及其事件/幂等别名）。归档目录由 `BUSINESS_RETENTION_ARCHIVE_PATH` 指定，默认 `/data/business-retention-archive`，必须在持久卷并纳入备份，否则已清理数据无法恢复。自动 sweep 永不删除或轮转 `audit_events`；审计长期保留、归档轮转和磁盘容量告警仍由运维另行配置。建议在低峰先检查再执行：
  ```sh
  compose exec -T business-api python -m graph_service.business.retention plan
  compose exec -T business-api python -m graph_service.business.retention run
  ```
  报告为 JSON，包含各类别 cutoff、归档/清理/延迟数量、`has_more` 和 `next_cursor`；预算用尽时按 `business_decisions.md` 0.10 使用相同 `--now`/设置和 `--cursor` 续跑。归档目录和保留窗口的恢复/备份责任仍在部署方；文档级删除请求只支持待审核意向登记与有范围状态读取（`GET/POST /api/v1/documents/{document_id}/deletion-request`，不执行删除或启动 worker），保留期限业务批准、删除审核/批准执行、处理副本删除、归档文件自动轮转/磁盘告警、图谱退役或多副本恢复演练仍未实现。

### 角色门控审核与导出门禁

- 角色定义见 `server/graph_service/business/auth.py`：`read_only`、`reviewer`、`data_preparer`、`data_admin`、`system_admin`；bootstrap 首位管理员为 `system_admin`。系统设置与用户/角色管理（`/api/v1/system-settings`、`/api/v1/users`）仅 `system_admin`；场景模板创建/版本/送审/发布/停用为 `data_admin`/`system_admin`，场景模板审核为 `reviewer`/`system_admin`；场景实例与任务创建为 `data_admin`/`data_preparer`/`system_admin`。
- 文档写操作（登记 `POST /api/v1/documents`、分块预览/采用 `POST /api/v1/documents/{document_id}/chunk-preview` 与 `PUT /api/v1/documents/{document_id}/chunk-profile`、直接单页增强 `POST /api/v1/documents/{document_id}/pages/{page_number}/enrich`、批量页增强任务 `POST /api/v1/documents/{document_id}/page-enrichment-jobs`、入图 `POST /api/v1/documents/{document_id}/ingest`）要求 `data_admin`/`data_preparer`/`system_admin`，并校验目标 `corpus_id` 和 `group_id` 范围；`data_admin`/`system_admin` 可跨范围。图谱抽取配置写入、关系端点更正、来源导出策略写入与导出撤销仅 `data_admin`/`system_admin`。
- 审核角色：样本审核 `PATCH /api/v1/samples/{sample_id}/review` 与退回重生成 `POST /api/v1/samples/{sample_id}/return`、图谱关系复核 `PUT /api/v1/graph/relations/{edge_uuid}/review` 要求 `reviewer`/`data_admin`/`system_admin`；场景模板审核要求 `reviewer`/`system_admin`。
- 任务查询/取消：所有 `/api/v1/jobs` 路由需要已认证会话，并按任务载荷中的 `graph_scope` 与 `corpus_id`/`corpus_ids` 过滤；`data_admin`/`system_admin` 可跨范围，其他账号只看到分配范围内的任务，不可见任务统一返回 404。`GET /api/v1/jobs`、`GET /api/v1/jobs/{job_id}`、`GET /api/v1/jobs/{job_id}/events` 用于查询；`GET /api/v1/jobs/queue-depth` 仅 `data_admin`/`system_admin`；`POST /api/v1/jobs/{job_id}/cancel` 要求 `data_admin`/`data_preparer`/`system_admin` 且任务可见。
- 场景模板四眼控制：`BUSINESS_SCENARIO_REVIEW_SEPARATION` 是部署默认值（默认 `false`）；`system_admin` 可在“系统设置”保存运行时值并优先于环境变量。开启后，提交某模板版本的账号不能批准或拒绝同一版本（返回 403 可操作错误）；升级前已处于待审核且没有可信提交人记录的历史版本，会提示由数据管理员重新送审以记录提交人。
- 删除请求登记：文档级删除请求只支持待审核意向登记与有范围读取，不执行删除或启动 worker。`GET /api/v1/documents/{document_id}/deletion-request` 对有文档范围的已认证角色返回文档状态与待审核请求匹配情况（当前来源快照摘要仅 `data_admin`/`system_admin` 可见）；`POST /api/v1/documents/{document_id}/deletion-request` 仅 `data_admin`/`system_admin` 可提交当前来源快照摘要和去空白后不超过 2000 字符的原因，同账号同来源同原因的精确重试幂等。删除审核/批准执行、处理副本删除及业务批准的保留期限尚未实现（见 `business_decisions.md` 0.10）。
- 导出门禁：导出预览 `POST /api/v1/datasets/export/preview`、正式导出 `POST /api/v1/datasets/export` 与下载 `GET /api/v1/datasets/exports/{export_id}/download` 仅 `data_admin`/`data_preparer`/`system_admin`；导出列表 `GET /api/v1/datasets/exports` 对 `reviewer`/`read_only` 也可见但受范围过滤；撤销 `POST /api/v1/datasets/exports/{export_id}/revoke` 仅 `data_admin`/`system_admin`。正式导出要求解析后的代码版本非空且不为 `unknown`：优先读取运行时 `BUSINESS_CODE_VERSION`，未设置或为空时回退到镜像内置 `VCS_REF`；否则预览在 `warnings` 中提示、正式导出返回 HTTP 422 且不生成 manifest 或下载文件。manifest 记录代码版本、样本、来源文档版本、场景快照/模板版本、筛选条件、范围、校验结果与文件哈希。当前仍没有具名审批人流程或业务批准的保留期限/删除审批；审计只追加且自动 sweep 不轮转，`archive-audit` 仅只读复制审计前缀，审计轮转/异地备份由运维负责。

### 发布分支与版本处理（1.1.0 业务线）

- 版本与分支策略以 [CONTRIBUTING.md](../CONTRIBUTING.md) 的 Branch and Version Policy 为准：当前 1.1.0 业务线的版本源为 `pyproject.toml`（`version = "1.1.0"`），`origin/main` 仍报告 `1.0.0rc1` 预发布而非稳定版；1.1.0 尚未发布，不得宣称已发布或为此修改版本源。
- 分支名必须带固定版本段：`todo/1.1.0/...`、`fix/1.1.0/...`、`process/1.1.0/...`、`release/1.1.0`、`backport/1.1.0/...`；功能、修复、文档和流程分支以 `codex/business-container-guidance` 为 base，不直接向 `main` 推送或合并。只有完成需求、测试、安全与部署验收的 `release/<version>` PR 才面向 `main`；共享分支禁用 force push，不修改托管分支保护或仓库设置。
- 生产部署应为 `BUSINESS_CODE_VERSION` 设置本次实际发布版本或源码修订（例如 `1.1.0-<short sha>`），不得保留空值、`unknown` 或开发 Compose 的 `development`。运行时非空且非 `unknown` 的 `BUSINESS_CODE_VERSION` 优先，未设置或为空时正式导出的代码版本回退到镜像内置 `VCS_REF`；两者均无效时预览给出 warning，正式导出返回 HTTP 422。
- `VCS_REF` 是构建参数，写入镜像内置回退值和 OCI `org.opencontainers.image.revision` 标签，不是镜像内源码或构建来源的已验证证明；修改后必须重建共享后端镜像并同时重新创建 `business-api` 与 `business-worker`。修改 `BUSINESS_CODE_VERSION` 等运行时 env 无需重建镜像，但同样必须一起重新创建两个服务。

### 升级与应急

- 升级前：确认 `compose ps` 四个长运行服务均为 `healthy`，记录检出源码的 `git rev-parse HEAD` 与 `BUSINESS_CODE_VERSION`/`VCS_REF`，不要把完整 env、带凭据的输出或未脱敏的容器配置贴入日志或工单；按“运行身份、持久卷属主与资源上限”的停写者流程把 `business_data` 卷归档到仓库外权限受限目录。该流程只备份 `business_data`（SQLite、文档与持久状态文件），不备份 env 文件/密钥或 `neo4j_data`；`neo4j_data` 需按独立 Neo4j 运维流程另行备份（未在目标环境验证），如需另存 `$BUSINESS_ENV` 应保留在仓库外并保持 `600` 权限。
- 常见故障按“健康检查与日志诊断”和“队列可观测性与告警边界”定位；`business-worker` 不推进时检查 `GET /api/v1/jobs/queue-depth` 的 `expired_running_leases`/`unreconciled_terminal`/最老可领取等待时长与 worker 日志；模型配置漂移或不可验证状态按“模型供应商配置与变更”修复配置后重新提交（文档入图可在修复后重试写入图谱），旧 queued/retry_wait 任务不自动重试，不手工修改 SQLite。
- 应急升级/数据异常：先停止写入（`compose stop business-api business-worker`；`web` 不写 `/data`），保留卷与日志，不要直接修改 SQLite 或 `/data` 卷。`business_data` 按停止写者快照流程恢复，并在启动前离线核对/修复属主（tar 可能保留旧数字 UID 或 root；仅对对应卷使用 `10001:10001`）。隔离演练 `scripts/business_recovery_drill.py` 只使用临时目录合成数据且不挂载业务卷，不是生产恢复流程，不能直接用于生产卷。仓库没有生产整栈恢复脚本或 SQLite+文档+Neo4j 配对恢复/校验流程；`neo4j_data` 按独立 Neo4j 运维流程恢复并在启动前确认健康（未在目标环境验证）。
- 升级/应急仍待目标环境与业务签字（TODO 9.7/9.8/9.10/9.11/9.12）：真实密钥管理与轮换（含现有 Neo4j 卷密码轮换）、目标环境持久卷/镜像构建、SQLite+Neo4j 配对备份恢复与容灾演练、配对恢复后重启/健康验证、告警路由/阈值/指标导出、保留期限与删除审批/执行、归档轮转/磁盘告警、批量导入/重提等均未在目标环境验证；升级前按“当前未实现或未验证的运维步骤”确认范围。

### 当前未实现或未验证的运维步骤

- 在目标环境使用真实密钥管理、持久卷和镜像构建运行生产 Compose，执行重启、密钥注入、SQLite+Neo4j 配对备份恢复及容灾演练（TODO 9.11/9.12 保持未完成；本地拓扑冒烟不替代目标环境）。
- 正式密钥管理/轮换策略与自动化（包括现有 Neo4j 数据卷的密码轮换）、保留期限业务批准与删除审批/执行流程、审计历史自动轮转/异地备份、归档文件轮转/磁盘容量告警和数据删除演练（TODO 9.7/9.8/9.10 未完成）。
- 指标导出、告警路由、阈值配置、集中式日志、SLO/SLA 和多副本高可用；当前只有容器健康探针、有界日志和队列深度接口。
- 批量导入/目录导入 CLI、文档删除审核/批准执行 API（现有删除请求接口仅登记待审核意向）、通用任务重提/删除/修复命令、模型供应商连接测试或运行时供应商设置 UI/API。
- 生产级全栈备份恢复、跨模块统一迁移协调器或故障切换流程；本节新增的运维步骤尚未在目标环境执行，文档完成不等于操作验收或业务签字。

## 停机与排空

四个长期运行服务都显式设置 `stop_grace_period`，不再依赖 Docker 默认的 10 秒后 SIGKILL：`business-api` 120 秒、`business-worker` 120 秒、`web` 30 秒、`neo4j` 120 秒。`docker compose stop/down` 按依赖逆序停止服务，每个服务在自己的时限内处理停止信号（默认 SIGTERM；`web` 镜像声明了 `STOPSIGNAL SIGQUIT`），超时才被强制杀死，因此一次停机的等待时间是有界的。`tests/business_core/test_business_compose_config.py` 断言这些值以及所有业务服务都有该配置；调整时限时必须同步更新测试和本节说明。

- `business-api`：uvicorn 收到 SIGTERM 后停止接受新连接并等待在途请求。大文件上传解析、教师评分和导出等同步请求可能较慢，120 秒是尽力而为的上限；uvicorn 未设置 `timeout_graceful_shutdown`，因此 Docker 的时限就是最终边界。超时强杀时 SQLite 写事务保持原子，客户端会收到断连并需重试。
- `business-worker`：worker 收到 SIGTERM 后设置停止事件，不再认领新任务，正在执行的任务继续运行，并由每 60 秒续租的 180 秒租约保持归属。120 秒内完成的任务正常写入终态；未完成的任务在 SIGKILL 后由租约到期（最多 180 秒）被其他 worker 重新认领，不会永久卡住。交互式 SIGINT（Ctrl+C）仍立即取消。
- `web`：镜像声明的 `STOPSIGNAL SIGQUIT` 让 nginx 优雅关闭，完成在途静态或代理响应后再退出；30 秒是有界上限。
- `neo4j`：镜像以 tini 转发停止信号；120 秒用于正常关闭存储和 checkpoint，避免默认 10 秒强杀造成非正常关闭。

## 尚未完成的运行与发布工作

- 将用户与会话存储从单节点 SQLite 迁移到受支持的关系数据库，并补充 MFA、凭据恢复和多设备会话管理流程。当前登录限速为单节点持久实现，尚未完成多副本策略验证。
- 将任务队列迁移到支持多副本的持久化工作流，并完成 worker 重启恢复和可观测的失败重试演练。文档登记/解析、教师评分、导出以及直接单页增强 API（`POST /api/v1/documents/{document_id}/pages/{page_number}/enrich`）仍由 API 请求同步执行；UI 选择一页或多页后提交的批量页增强任务（`POST /api/v1/documents/{document_id}/page-enrichment-jobs`）、文档入图和单轮生成由 SQLite 持久队列异步处理，单节点 worker 并发可配置为 1-16。单节点已有终态失败对账：仅 `failed` 的 `document_ingest` 且文档仍为该任务占用的 `processing` 时释放为 `failed`、保留来源并允许重提，不做自动重试；多副本恢复、备份恢复和容灾演练仍未完成。
- 完善整书 Graphiti 摄取的节流、分块预算和模型故障恢复。摄取已通过后台任务按稳定 chunk ID 处理并可重试，但真实模型空响应、格式错误、全书完成率和队列重启恢复仍需用完整语料验收。
- 为长篇扫描书籍补充续跑验收、区域级图表来源验证和精度抽样。页面视觉识别任务已接入可恢复后台任务；已记录一份 437 页扫描 PDF 完成 437/437 页视觉识别和 140/140 个分块入图，但关系证据的人工复核发现页码错位和宽泛归纳，仍需审计页面状态、失败页及识别结果质量，并建立标注集评估语义蕴含与准确率。测试语料中仍有其他扫描 PDF 页面待识别。
- 将 SQLite 元数据迁移到受支持的关系数据库，将本地 PDF 卷迁移到具备备份与访问策略的对象存储。
- 完成导出历史、撤销/删除流程及目标训练框架读取器 round-trip 验收。系统已有持久导出记录、manifest、哈希校验、有效期、范围过滤和 schema reader 检查；外部框架实读及大规模批次边界仍待验证。
- 完成跨语料授权、数据删除/保留、审计备份恢复、训练框架读取器和目标环境容灾验证。
- 在目标环境使用实际密钥管理与持久卷构建并运行生产 Compose 服务。当前生产镜像和 Compose 定义已提供，但尚未完成目标环境部署及备份恢复演练。
