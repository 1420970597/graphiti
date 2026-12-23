# 业务应用部署基线

该部署基线运行独立 B/S 业务应用，不将 Graphiti 参考 REST API 或 MCP Server 暴露到业务网络。当前实现用于单节点开发和首期验证，SQLite 元数据、Docker 文件卷与单进程 API 不能视为已完成的高可用生产方案。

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

仓库跟踪的示例文件故意不完整：`NEO4J_PASSWORD`、`BUSINESS_AUTH_BOOTSTRAP_USERNAME` 与 `BUSINESS_AUTH_BOOTSTRAP_PASSWORD` 均留空，因此刚复制且未编辑的文件无法启动业务栈。`NEO4J_PASSWORD` 为空时 Compose 拒绝渲染配置；用户表为空且没有管理员时 API 拒绝启动。首次启动必须设置唯一的 `NEO4J_PASSWORD`，并同时设置两个 bootstrap 值以创建初始管理员；管理员就绪后应再次清空这两个 bootstrap 值，已有用户数据库会忽略它们并在不设置时正常重启。旧版模板副本若仍保留已公开的示例 bootstrap 密码，首次启动会以固定错误消息失败且不创建任何账户。已有部署的 env 文件与数据库保持原样：本次模板变更不会轮换密钥，也不会迁移已保存的用户。用户账户、角色、语料范围、图谱范围和登录会话存放在业务 SQLite 数据库中。密码使用 scrypt 哈希，数据库只保存随机会话令牌的 SHA-256 摘要。管理员可通过系统设置创建和停用用户、分配角色与范围、重置密码。角色包括 `data_admin`、`data_preparer`、`reviewer`、`read_only` 和 `system_admin`。非管理员账户必须配置所需的语料和图谱范围，未配置范围的账户不具备相应范围访问权限。`data_admin` 与 `system_admin` 可跨范围访问。bootstrap 环境变量只在用户表为空时使用，首位管理员就绪后可从部署环境移除，后续账户变更以数据库记录为准。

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

`.env.business` 仅配置 `docker-compose.business.yml` 显式传入的值。`LLM_API_KEY` 与 `NEO4J_PASSWORD` 为必填（缺失时 Compose 拒绝渲染配置）；空数据库首次启动必须同时提供 `BUSINESS_AUTH_BOOTSTRAP_USERNAME` 与 `BUSINESS_AUTH_BOOTSTRAP_PASSWORD`，首位管理员创建后可留空。只设置其中一项会启动失败；即使提供了用户名，已公开的示例 bootstrap 密码也会被拒绝。正式导出优先读取 `BUSINESS_CODE_VERSION`，未设置或为空时回退到镜像内置的 `VCS_REF`。最终版本去除首尾空白后为空或为 `unknown` 时，仍可启动并使用导出预览。其余设置因 Compose 提供默认值或应用派生持久默认路径而保持可选：

- `BUSINESS_WORKER_CONCURRENCY`（1-16，默认 4）与 `BUSINESS_PAGE_ENRICHMENT_CONCURRENCY`（1-4，默认 2）分别控制 `business-worker` 的任务并发和批量页增强页级并发。每个作业尝试另有基于单调时钟的总时限/无进展时限：生成 1 小时/5 分钟、文档入图 4 小时/15 分钟、页增强 2 小时/15 分钟；租约续期不计为进展，超时后先取消下游，能排空的尝试才按有界策略重试，不能排空的尝试直接终态。PDF 渲染和同步 SDK 调用运行在原生线程中，asyncio 取消不能强制终止线程；业务写入仍由作业租约围栏保护，同时运行的作业尝试（含未排空的保留任务）合计不超过 `BUSINESS_WORKER_CONCURRENCY` 个，占满后暂停领取新作业。
- `BUSINESS_JOB_ACTIVE_LIMIT`（默认 200）与 `BUSINESS_JOB_ACTOR_ACTIVE_LIMIT`（默认 50）由 `business-api` 读取，在同一入队写事务内分别限制全局活动任务积压和单个已认证账号的活动任务数；精确幂等/活动资源重放不受上限影响，超限分别返回固定脱敏 503 与 429。旧任务没有可信账号归属时只计入全局积压。`system_admin`/`data_admin` 可通过 `GET /api/v1/jobs/queue-depth` 查看聚合深度和配置上限。
- `BUSINESS_MODEL_CALL_CONCURRENCY`（1-16，默认 4）、`BUSINESS_MODEL_CALL_ACTOR_CONCURRENCY`（1-4，默认 1）、`BUSINESS_MODEL_CALL_ACTOR_WINDOW_LIMIT`（默认 30）与 `BUSINESS_MODEL_CALL_ACTOR_WINDOW_SECONDS`（默认 900）由 `business-api` 读取，限制直接单页增强与教师评分等同步模型调用的全局并发、每账号并发和每账号滚动窗口；超限立即返回固定脱敏 503/429 与 `Retry-After`，不排队等待。
- `BUSINESS_GRAPH_INGESTION_WINDOW`（1-64，默认 4）限制每个 API/worker 进程内单图谱并发摄取单元数。
- `BUSINESS_GRAPH_INGESTION_STATE_PATH` 留空时在持久 `business_data` 卷内派生 `/data/business.db.graphiti-ingestion.sqlite3`，与 `/data/business.db` 位于同一目录且文件名不同；如显式配置，必须使用持久 SQLite 路径并与 `BUSINESS_DATABASE_PATH` 分离。
- `BUSINESS_RETENTION_ARCHIVE_PATH` 是运维保留命令的归档目录，Compose 默认 `/data/business-retention-archive`。它必须位于持久卷并纳入备份，否则已清理的会话/任务事件/导出 manifest 无法恢复；`BUSINESS_*_RETENTION_DAYS` 与批大小见 `.env.business.example` 和决策记录 0.10。保留命令不由服务自动调度。
- `BUSINESS_AUDIT_READ_SAMPLE_RATE`（0.0-1.0，默认 1.0）由 `business-api` 读取。默认完整请求审计；仅在运维显式调低时，已认证、成功（<400）、安全方法且精确命中非敏感元数据白名单（当前只有 `GET /api/v1/documents/formats`）的请求级审计才可能被采样跳过；写操作、失败读取、登录/会话、事务内审计与白名单外读取永不采样，设置读取失败时回退完整审计。
- `BUSINESS_SCENARIO_REVIEW_SEPARATION`（默认 `false`）由 `business-api` 读取。设为 `true` 后，场景模板版本的提交人不能审核自己提交的同一版本（批准和拒绝都会被拒绝并返回可操作的错误），其他具备审核权限的账户仍按现有状态机审核；提交人身份取自服务端会话关联的稳定用户 ID，而不是客户端字段或用户名。发布、停用、复制和任务快照行为不变。升级前已处于待审核且没有可信提交人记录的历史版本，会提示由数据管理员重新送审以记录提交人，重新送审后可继续正常审核；已发布的历史模板不受影响。
- `LLM_BASE_URL`、`LLM_MODEL_ID`、`EMBEDDING_MODEL_ID`、`EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`、`EMBEDDING_DIM`（默认 4096）与 `GRAPHITI_EMBEDDING_MODEL` 用于选择模型端点和模型；`EMBEDDING_MODEL_ID` 留空时使用缓存于 `/data/models` 的本地 FastEmbed 模型，设置外部嵌入模型时必须同时提供 `EMBEDDING_API_KEY` 与 `EMBEDDING_BASE_URL`。
- `BUSINESS_WEB_PORT`（默认 8080）仅改变宿主机到 web 容器 8080 监听端口的映射；`NEO4J_USER` 默认 `neo4j`；`VCS_REF` 为可选镜像构建元数据和回退值。

Compose 固定 `/data` 业务数据库与文档路径、`GRAPHITI_TELEMETRY_ENABLED=false` 和 `BUSINESS_TRUST_PROXY_HEADERS=true`（只表示信任前端覆盖后的单一 `X-Real-IP`，不表示信任任意客户端转发头；外层代理信任另见“外层 TLS 代理与真实客户端地址”）；未由 `docker-compose.business.yml` 转发的设置（例如服务端会话 TTL）保持代码内置默认值。

### 上传大小与临时存储

文档登记各层的上限与默认行为：

| 层 | 上限 | 默认行为 |
| --- | --- | --- |
| 前端预检 | `GET /api/v1/documents/formats` 的 `max_file_bytes`（512 MiB） | 选择或提交时只读 `file.size`；超限不读取文件内容，接口不可用时回退到同一常量 |
| web 代理，文档登记路由 | 513 MiB 整请求 | 覆盖 512 MiB 文件及 multipart 边界、字段头和元数据；请求体流式转发，不写入 web tmpfs |
| web 代理，其他路由 | 512 MiB 整请求 | 保持 nginx 默认请求缓冲 |
| API 单文件 | 512 MiB | 超过时返回 413；路由按 1 MiB 分块暂存到 `BUSINESS_STORAGE_PATH` 并原子发布 |
| API `/tmp` | 600 MiB tmpfs | Starlette 对超过 1 MiB 的文件部分按请求暂存；一个最大文件可容纳 |

512 MiB 是代码上限。文档登记路径预留 1 MiB，用于正常 multipart 请求的元数据、边界和字段头。`DocumentRegistrationFields` 的文本字段上限合计 7,400 个字符，按每字符最多 4 个 UTF-8 字节计，字段值约占 29 KiB，另外还有少量数值和枚举字段。该路径使用 HTTP/1.1 向上游转发，使带 `Content-Length` 和分块传输的请求都可流式转发。

资源权衡：`business-api` 保持 2 GiB 内存上限与 600 MiB `/tmp`。两个并发最大上传的 multipart 暂存会超过 600 MiB；每进程 2 个登记信号量在解析后才生效，不是聚合暂存上限。扩大 tmpfs 会占用同一内存预算并挤压 PDF 解析所需内存，因此保持现配额并明确该边界。`web` 容器保持 768 MiB 内存与 600 MiB `/tmp`，文档登记请求体不再占用其 tmpfs；其他路由仍按各自整请求上限缓冲。若部署在外层 TLS 代理之后，该代理的请求体上限也必须至少允许 513 MiB，并应同样流式转发，否则文档登记仍会在更外层被拒绝。

新部署统一使用显式独立项目 `-p graphiti-business` 与上述仓库外受保护 env 文件。已有部署升级必须沿用其现有项目名和卷，不能盲目换名、重建或删卷，也不能与开发或参考栈共用项目名；旧部署若仍与开发或参考栈同名，应先备份并规划隔离迁移，不要直接切换项目名或删除数据卷。

前端默认绑定 `0.0.0.0:8080`，可通过 Docker 主机地址访问。web 容器对 SPA、静态资源、API 与错误响应统一发送 CSP、`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、`Referrer-Policy: no-referrer` 与 Permissions-Policy；纯 HTTP 监听不发送 HSTS（浏览器在 HTTP 上会忽略），若部署在反向代理后面，应由外层 TLS 代理终止 HTTPS、补充 HSTS 并限制访问来源（真实客户端地址的可信传递见“外层 TLS 代理与真实客户端地址”）；也应通过宿主机防火墙限制未授权网络。API 不发布宿主机端口，Neo4j 只加入内部 `graph` 网络，业务 SQLite 文件和 PDF 文件保存在 `business_data` 卷中，Neo4j 持久数据保存在 `neo4j_data` 卷中。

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

Neo4j 使用独立的 `neo4j_data` 卷，不能套用 10001 的属主修复：固定镜像的 entrypoint 以 root 启动、准备 `/data` 和 `/logs`，再切换到 uid `7474` 运行 JVM。恢复后只需确认该卷可写；不要把 `neo4j_data` 改成 `10001`。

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

日志轮转只约束 Docker 的 json-file 驱动（stdout/stderr）。容器内应用自己写出的日志文件（例如 Neo4j 的 `/logs`）不受此限制，也不会被轮转；它们不属于 `business_data`/`neo4j_data` 的业务数据备份范围。`web`、`business-api` 和 `business-worker` 的根文件系统只读，其 `/tmp` 为有界 tmpfs；Neo4j 不在此范围。

Neo4j 保留原有的 `no-new-privileges`，并新增有界日志和 pids 上限，但没有加入 `cap_drop: ALL` 或 `read_only: true`。固定镜像的 entrypoint 以 root 启动，递归准备 `/data`、`/logs` 和 `NEO4J_HOME`，再通过 `su-exec` 切换为 uid `7474`；`cap_drop: ALL` 会移除其启动所需的 CHOWN、SETUID、SETGID 等能力，`read_only` 还需要为 `/logs`、运行目录和 `/tmp` 提供可写挂载并验证重启。未在隔离 smoke 中证实前，这些调整可能让数据库目录不可写或以错误身份运行，因此不采用。后续若要继续硬化，应在独立 Compose 项目、匿名数据卷、合成凭据、无宿主机端口和 `GRAPHITI_TELEMETRY_ENABLED=false` 下启动 Neo4j，验证健康检查、写入、重启和恢复后再修改。

网络按访问需求拆分为 `application`、`provider_egress` 和内部 `graph`。`application` 与 `provider_egress` 都是普通桥接网络，不是 `internal`；`graph` 设置为 `internal: true`，只承载 API、worker 与 Neo4j 的内部通信。`web` 加入 `application`。`business-api` 加入 `application` 和 `graph`，因此在默认 Docker 桥接配置下具备出站能力；配置外部模型时，API 在检索查询向量、直接单页增强 API 和教师评分等请求路径也会调用外部嵌入、LLM 或视觉服务。`business-worker` 加入 `provider_egress` 和 `graph`，不加入 `application`，通过 `provider_egress` 访问外部模型服务。`neo4j` 只加入内部 `graph`，没有 `application` 或 `provider_egress` 的默认出口，也不发布宿主机端口或使用 host 网络。

Compose 只通过服务是否加入非 internal 网络提供默认出站能力，并未按目的地址、域名或端口做限制，也不是只允许 worker 访问外部模型。部署方仍须在宿主机防火墙、代理或网络策略中限制未授权的入站访问，并按提供方地址、端口及组织策略放行或收紧 API、worker 所需的出站 HTTPS（同时考虑 `web` 所在的 `application` 网络）；需要代理时应配置转发规则和 DNS，禁止绕过代理的直连出口，不得为了模型访问而公开 Neo4j。

`business-worker` 在 `depends_on` 中同时要求 `neo4j` 和 `business-api` 达到 `service_healthy`，`business-api` 也要求 `neo4j` 健康。因此在受支持的 `docker compose up` 冷启动顺序中，Neo4j 先健康，API 完成启动与自身 schema 初始化并通过健康检查后，worker 才启动。这是 Compose 的启动编排。

业务 API 与 worker 的 `/healthcheck` 保持未认证进程存活契约（进程存活时返回 200）。`/readyz` 是未认证的限定时间就绪检查：分别执行轻量 SQLite 查询与已配置 Neo4j 的只读 `RETURN 1 AS ok` 查询，不调用外部 LLM/嵌入服务，失败时仅返回组件状态而不暴露异常、路径或凭据细节；未配置为 Neo4j 后端时不要求 Neo4j。worker 的 `/readyz` 还要求所有槽位的实际循环心跳在有效期内：空闲轮询、可重试 SQLite 退避、认领/对账以及长时间任务租约续期期间都会更新心跳，避免正常空闲或长任务被误判为不就绪。共享业务镜像的 `HEALTHCHECK` 使用 `graph_service.business.health_probe`，根据容器入口探测 API 的 `127.0.0.1:8000/readyz` 或 worker 的 `127.0.0.1:8081/readyz`，因此脱离 Compose 单独运行 worker 时也使用同一就绪语义；开发与生产 Compose 的 `business-api` 和 `business-worker` 探针同样探测 `/readyz`，worker 的健康端口仍只绑定容器内回环地址，不发布宿主机端口。`/api/v1/health` 需要 bearer 会话，并检查业务 SQLite 连接就绪状态。

代码侧并非完全没有保护：`BusinessRepository.initialize()` 与 `SQLiteJobQueue._initialize()` 等 schema 初始化在 `BEGIN IMMEDIATE` 事务内执行，队列与身份存储启用 WAL、`busy_timeout` 和锁冲突重试。`server/tests/test_business_concurrent_startup.py` 覆盖单节点 API 与 worker 并发冷启动及旧库迁移，属于单节点启动回归，不是多副本并发迁移或生产容灾验证。各模块仍各自执行建表或局部迁移（仓储、队列、身份、文档、来源策略等），没有覆盖全部模块的统一迁移协调器、全局迁移锁或跨模块版本编排；生产备份恢复、故障切换、多副本并发迁移和容灾演练均未完成。因此不能把该单节点回归等同于多副本安全或生产容灾能力，也不应只依赖 Compose 顺序；后续仍需统一迁移管理并补做生产恢复与并发验证。

开发与业务 Compose 的 Neo4j 健康检查都使用镜像内已有的 `wget` 和 `jq`，在容器内解析 `NEO4J_AUTH` 认证后向 `http://localhost:7474/db/neo4j/tx/commit` 提交只读 `RETURN 1 AS ok` 查询，并同时校验 HTTP 请求成功、响应 `errors` 为空、列名和结果行符合预期；不启动 `cypher-shell` JVM，也不把端口连通或首页 200 当作健康。认证信息写入权限受限的临时 `wget` 配置并在退出时清理，不进入命令行参数或健康日志；容器变量在 Compose 中转义，避免被宿主环境插值误读。两项检查均设置 `interval: 10s`、`timeout: 5s`、`retries: 12`、`start_period: 30s`，不安装依赖，也不改变现有端口绑定、网络隔离或对外暴露。

业务与开发镜像使用多架构 manifest digest 固定 `python:3.12-slim`、`node:22-alpine`、`nginxinc/nginx-unprivileged:1.27-alpine`、`neo4j:5.26-community` 和 `falkordb/falkordb:latest`，并保留原 tag 供辨认。更新时用 `docker buildx imagetools inspect` 确认 digest 同时包含 linux/amd64 和 linux/arm64，再同步替换各处引用。

业务 CI 运行 `scripts/check_business_container_smoke.sh` 检查两种架构的 manifest，以及 Neo4j 健康检查所需的 `wget`、`jq`、`base64`、`mktemp`、`tr` 和 nginx 所需的 `wget`。脚本用合成凭据和匿名数据卷，在独立 Compose 项目的内部 `graph` 网络中启动 Neo4j，等待实际健康检查通过。该步骤只运行 Neo4j，运行器为 linux/amd64，无宿主机端口和部署环境文件，并需要支持 `!override` 的 Docker Compose 2.24.4+。`scripts/check_business_upload_proxy_smoke.sh` 在固定 nginx 镜像中校验 `frontend/nginx.conf` 语法，并用缩小上限的同一配置和本地上游验证 multipart 余量、其他路由上限、413 拒绝与流式转发；只发送合成字节，不发布端口，也不需要外部网络。`scripts/check_business_nginx_security_headers.sh` 用同一 nginx 镜像渲染真实配置和合成 SPA 产物，对 SPA 导航、深链接、静态资源缺失、API 成功/错误、nginx 502 与 413 响应逐一断言安全头恰好一份，并确认 API 自带的 `Cache-Control`、`WWW-Authenticate`、`Content-Disposition` 与 bearer 转发未被改写或重复；同样只使用合成上游与临时文件，不发布端口、不使用真实凭据或外部网络。`scripts/check_business_real_ip_smoke.sh` 在同一 nginx 镜像和共享回环命名空间中验证：默认不信任转发头时直连客户端保持区分；经本地外层测试代理后默认退化为共用代理地址；只信任实际代理地址后恢复客户端区分且客户端伪造的转发头无效；信任无关地址不会生效。它不创建地址池、不发布端口，也不使用真实服务、凭据或外部网络；真实部署中的 Docker 端口发布/NAT 可能改变代理看到的来源，操作员必须以实际观测地址配置信任。

### 本地生产拓扑冒烟

`scripts/check_business_production_topology_smoke.sh` 是 9.11/9.12 的可重复本地验证切片，不属于默认 CI。它用 `git archive` 只取当前提交的 tracked 文件（Compose 定义同样从该归档读取，而不是工作区），按运行标签构建后端（带 `VCS_REF` 和 OCI revision 标签）与前端镜像，再以合成临时凭据、关闭遥测、显式已知空闲子网和无宿主机发布端口的方式启动完整 `docker-compose.business.yml` 拓扑；所有容器只加入本项目自己的 `application`、`provider_egress` 和内部 `graph` 网络，且每次 Docker 调用共用同一个已解析的端点。脚本等待 Neo4j、web、API、worker 的真实健康检查，从项目内部经 web/nginx 完成 bootstrap 管理员登录、合成 Markdown 文档登记与回读（原始文件 SHA-256、来源块、分块、元数据与范围一致），检查 `/data` 命名卷属主为 `10001:10001` 且不含明文凭据；移除 bootstrap 设置并强制重建 API/worker/web 后，验证旧会话、同一文档（含原始字节 SHA-256 复检）、重新登录和卷属主仍然有效；最后用一次性中性标记验证 `neo4j_data` 卷在 Neo4j 容器重建后仍持久。脚本还断言拓扑只含 `web`/`business-api`/`business-worker`/Neo4j，无 MCP、开发或测试服务、无源码 checkout 挂载、无宿主机端口，前后端镜像配置和历史不含凭据，worker 为非 root；镜像内容扫描以合成 canary 证明其会实际报错，并按 Compose 项目所有权标签和唯一镜像标签清理且检查无残留（Docker 查询失败也视为失败）。

2026-12-23 在单机 linux/amd64 上运行通过，测试修订为 `684b74e6a08a8f8686b8328deb401279fd479c26`。该主机缺少默认 `docker0` 网桥，因此仅对镜像构建使用 `BUSINESS_SMOKE_BUILD_NETWORK=host`；运行容器仍使用项目自有网络和显式已知空闲子网。该结果只证明本地生产 Compose 拓扑的构建、启动、健康、隔离、配置注入和命名卷跨重建持久化，不包含目标环境部署、数据备份恢复演练、真实模型调用或业务验收。

业务 API 使用用户名和密码登录，返回的 bearer 会话有时效且可通过退出登录、重置密码或停用用户撤销。角色和数据范围按数据库用户记录读取，不由静态访问令牌决定。登录失败请求按 15 分钟窗口限制为每个已验证来源地址最多 30 次、每个来源地址与规范化账号组合最多 10 次；不再设置仅按账号的全局桶，因此其他来源的失败无法锁定账号本身，成功登录只重置该来源与账号组合的失败计数。限速记录以摘要形式持久化在 SQLite 并设有行数上限；同一来源地址与规范化账号组合连续失败 3 次后，在 15 分钟硬阈值之前还会进入逐级延长的短冷却（从 5 秒起每次翻倍，最多 60 秒），冷却或硬阈值中的请求一律返回相同的固定 429 与 1–900 秒的准确数字 `Retry-After`，被拒绝的请求不会刷新冷却倒计时，成功登录清除该组合的失败计数与冷却。生产 Compose 仅信任前端容器转发的 `X-Real-IP`；`BUSINESS_TRUST_PROXY_HEADERS` 关闭时忽略该头并直接使用连接来源地址，其他转发头一律不读取。外层 TLS 代理的可信地址解析默认关闭，配置方法及未配置时的共享限速降级见“外层 TLS 代理与真实客户端地址”；启用时只应信任已配置的代理网段并由前端代理正确解析客户端地址。worker 任务并发数由 `BUSINESS_WORKER_CONCURRENCY` 配置，默认 4，范围为 1-16；单个批量页增强任务的页级并发数由 `BUSINESS_PAGE_ENRICHMENT_CONCURRENCY` 配置，默认 2，范围为 1-4。文档登记与解析在 API 请求内同步执行，每个 API 进程固定最多同时处理 2 个登记/解析请求（不新增操作员配置项）；直接单页增强与教师评分的同步模型调用由 `BUSINESS_MODEL_CALL_*` 的全局/账号并发与账号窗口准入限制，超限固定脱敏拒绝而不是排队：路由按有界分块暂存到 `BUSINESS_STORAGE_PATH` 下的隐藏临时文件，增量计算 SHA-256，在 512 MiB 上限内原子发布暂存文件，并在返回响应前将文档清单与分块同步写入 SQLite；PDF、DOCX、DOC 使用文件路径解析，解析与分块移入受限工作线程。TXT、HTML、Markdown 及仅支持字节接口的自定义适配器仍需在受限工作线程内将文件内容读入内存（受单文件上限约束）。FastAPI/Starlette 在进入路由前完成 multipart 解析，超过 1 MiB 的上传会由每个请求暂存到进程临时目录（生产 API 的 `/tmp` 为 600 MiB tmpfs），该 ASGI multipart 暂存阶段不受路由内 2 并发信号量约束。web 代理只在文档登记路由（`POST /api/v1/documents`）将整请求上限提高到 513 MiB（512 MiB 文件加上 multipart 边界、字段头与元数据余量），并以 `proxy_request_buffering off` 流式转发到 API，不再先写入 web 容器的 600 MiB `/tmp`；其他 API 路由保持 512 MiB 整请求上限。`web`、`business-api` 和 `business-worker` 使用非 root 镜像并设置 `read_only: true` 根文件系统；API 与 worker 可写的是 `/data` 持久卷，三者均可写各自的 `/tmp` tmpfs。Neo4j 服务未设置 `read_only: true`，不能被笼统包含在“只读根文件系统”范围内。生产环境镜像、Compose 配置与开发热重载配置分离。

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

2. 在 `$HOME/.config/graphiti/.env.business` 设置 `BUSINESS_TRUSTED_PROXIES_FILE=/etc/graphiti/trusted-proxies.conf`，再重新创建 web 服务。

web 以只读方式挂载该文件到 `/etc/nginx/snippets/trusted-proxies.conf`；未设置或留空时挂载仓库内只有注释的默认文件。不要列出 `0.0.0.0/0`、客户端网段或同时包含不可信容器的共享网桥：被列出的来源可以断言转发头。若链路上有多层可信代理，每一层都要单独列出。修改后应执行 `nginx -t` 并检查实际 `X-Real-IP`，而不是只按代理主机的地址推断。

本次不向 API 传递客户端提供的 `X-Forwarded-For` 链或 `X-Forwarded-Proto`：web 代理显式清空这两个头，只保留解析后的单一 `X-Real-IP`；TLS 边界在外层代理，应用不消费 scheme。如果将来需要原始 scheme，必须像真实地址一样只从已列出的可信 hop 推导，不能让任意请求头决定。开发栈的 Vite 代理直接设置 `X-Real-IP`，不使用该生产 nginx 片段。

### 队列可观测性与告警边界

`GET /api/v1/jobs/queue-depth`（`system_admin`/`data_admin`）在活动深度、调用者活动数与配置上限之外返回：`oldest_claimable_waiting_age_seconds`（最老可领取等待时长，秒，浮点；`null` 表示观测时刻没有可领取的 queued/retry_wait 任务）、`expired_running_leases`（`lease_expires_at <= now` 的 running 任务数）和 `unreconciled_terminal`（`domain_reconciled = 0` 的终态任务数，不解析 payload）。这些是只读监控信号，不含任务、用户、范围或错误标识；接口和部署都不提供告警路由、阈值配置、指标导出或生产 SLA。运维应按自己的部署基线消费这些信号，例如：

- 最老可领取等待时长持续上升或明显超过日常峰值：先判断是积压（可领取等待多）还是 worker 不再领取；积压时结合 `active` 与配置上限，worker 存活时检查其日志和并发。
- `expired_running_leases` 持续大于 0：worker 崩溃、重启或被杀死后租约未续期；检查 worker 进程、重启次数与日志。
- `unreconciled_terminal` 持续不降：终态对账补偿停滞；检查 worker 的对账循环、文档/任务状态和 `domain_reconciled=0` 的损坏行。

当前没有内置的指标导出、告警路由、值班通知、SLO/SLA，也没有备份恢复、数据删除或密钥轮换演练；单节点 SQLite 队列的监控不代表多副本恢复或容灾已验收。


## 尚未完成的运行与发布工作

- 将用户与会话存储从单节点 SQLite 迁移到受支持的关系数据库，并补充 MFA、凭据恢复和多设备会话管理流程。当前登录限速为单节点持久实现，尚未完成多副本策略验证。
- 将任务队列迁移到支持多副本的持久化工作流，并完成 worker 重启恢复和可观测的失败重试演练。文档登记/解析、教师评分、导出以及直接单页增强 API（`POST /api/v1/documents/{document_id}/pages/{page_number}/enrich`）仍由 API 请求同步执行；UI 选择一页或多页后提交的批量页增强任务（`POST /api/v1/documents/{document_id}/page-enrichment-jobs`）、文档入图和单轮生成由 SQLite 持久队列异步处理，单节点 worker 并发可配置为 1-16。单节点已有终态失败对账：仅 `failed` 的 `document_ingest` 且文档仍为该任务占用的 `processing` 时释放为 `failed`、保留来源并允许重提，不做自动重试；多副本恢复、备份恢复和容灾演练仍未完成。
- 完善整书 Graphiti 摄取的节流、分块预算和模型故障恢复。摄取已通过后台任务按稳定 chunk ID 处理并可重试，但真实模型空响应、格式错误、全书完成率和队列重启恢复仍需用完整语料验收。
- 为长篇扫描书籍补充续跑验收、区域级图表来源验证和精度抽样。页面视觉识别任务已接入可恢复后台任务；已记录一份 437 页扫描 PDF 完成 437/437 页视觉识别和 140/140 个分块入图，但关系证据的人工复核发现页码错位和宽泛归纳，仍需审计页面状态、失败页及识别结果质量，并建立标注集评估语义蕴含与准确率。测试语料中仍有其他扫描 PDF 页面待识别。
- 将 SQLite 元数据迁移到受支持的关系数据库，将本地 PDF 卷迁移到具备备份与访问策略的对象存储。
- 完成导出历史、撤销/删除流程及目标训练框架读取器 round-trip 验收。系统已有持久导出记录、manifest、哈希校验、有效期、范围过滤和 schema reader 检查；外部框架实读及大规模批次边界仍待验证。
- 完成跨语料授权、数据删除/保留、审计备份恢复、训练框架读取器和目标环境容灾验证。
- 在目标环境使用实际密钥管理与持久卷构建并运行生产 Compose 服务。当前生产镜像和 Compose 定义已提供，但尚未完成目标环境部署及备份恢复演练。
