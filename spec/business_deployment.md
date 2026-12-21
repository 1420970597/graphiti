# 业务应用部署基线

该部署基线运行独立 B/S 业务应用，不将 Graphiti 参考 REST API 或 MCP Server 暴露到业务网络。当前实现用于单节点开发和首期验证，SQLite 元数据、Docker 文件卷与单进程 API 不能视为已完成的高可用生产方案。

## 开发环境

开发 Compose 从仓库根目录的 `.llm_config` 读取 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL_ID`，并可选读取 `EMBEDDING_MODEL_ID`、`EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`。首次配置可复制 `.llm_config.example` 并将权限限制为仅当前用户可读。该文件不进入 Git 或 Docker 构建上下文。外部嵌入模型的向量维度需通过 `EMBEDDING_DIM` 配置，当前测试模型为 4096 维；本地多语言后备模型会补零到此维度。

启动本地容器：

```sh
docker compose -f docker-compose.dev.yml --profile integration up -d neo4j business-api business-worker web-dev
```

开发页面绑定 `0.0.0.0:5173`，可通过 Docker 主机地址访问 `http://<host-address>:5173/`。首次启动时，在未跟踪的 `.env` 文件或部署环境中配置 `BUSINESS_AUTH_BOOTSTRAP_USERNAME` 和高强度 `BUSINESS_AUTH_BOOTSTRAP_PASSWORD`，不要将真实密码提交到 Git。用户表为空且未配置 bootstrap 凭据时，API 启动失败关闭。首个管理员创建后可从部署环境移除这两个变量，已有用户数据库启动不再依赖它们。开发 API 端口仅映射到宿主机回环地址 `127.0.0.1:8010`。图谱服务使用 Graphiti 的 Neo4j 驱动。

外部嵌入模型未配置时，服务使用缓存于持久卷的本地多语言 FastEmbed 模型。图谱范围会绑定嵌入服务、模型和向量维度；更改配置后必须使用新范围或先迁移已有图谱数据。外部嵌入服务通过 `EMBEDDING_MODEL_ID`、`EMBEDDING_API_KEY` 和 `EMBEDDING_BASE_URL` 配置，当前已验证模型输出为 4096 维。未配置有效外部聊天模型密钥时，PDF 仍可解析并留存在业务库中，但 Graphiti episode 抽取不会成功。API 会保留失败状态，不能把“上传成功”解释为“已入图谱”。扫描页 OCR 和图片描述通过文档页面操作逐页调用外部视觉模型。入图前默认阻止未处理页，只有显式确认跳过后才会仅把当前已提取文本写入图谱。

业务 API 已提供场景版本与快照、文档登记和页级增强、Graphiti 摄取、带来源校验的图谱检索、单轮问题/think/答案生成、教师评分、人工审核、偏好对和 Alpaca/ShareGPT/GRPO/DPO 导出接口。检索接口只报告当前查询返回的实体、关系和来源，不代表全图覆盖率。以下为已记录的既有验证结果，不是本轮部署配置检查重新执行业务测试的结论。开发验证使用实际上传的两本公开书籍原页节选、聊天模型、视觉模型和嵌入模型完成了 OCR、分别入图及同范围检索。返回结果包含两份文档来源且没有未验证来源。另对一本 170 页原书完成全文文本解析和图谱摄取，27/27 个分块成功，图谱查询返回 25 条均可验证的关系证据。该结果仅说明这本书的文本分块摄取及查询证据校验通过，不代表该书全部页面的图像/OCR 已处理，也不代表整个语料库覆盖完整。另有一本 437 页扫描 PDF 已记录完成 437/437 页真实视觉识别及 140/140 个分块入图，图谱检索返回 10 条关系、11 个来源引用且 `unverified_source_count=0`；该结果证明任务完成及来源校验通过，不代表关系事实准确率或整个语料库覆盖已达到验收。旧记录的完整性报告因迁移将页数标为未验证，已用两种 PDF 读取器确认原文件为 437 页，第 9、11、25、437 页近乎空白；OCR 重复页诊断 v2 忽略少于 8 个字符的重复短文本（如 `USN`），但仍保留 OCR 内容和来源块，应用启动迁移会重算旧版本报告。人工复核还发现一条关系引用定位在 p128–131 而明确意图描述位于 p125，另有三条关系是缺少具体战术依据的宽泛归纳，仍需抽样审计和标注评测。

## 部署环境

复制 `.env.business.example` 到未纳入版本控制的部署密钥文件，设置唯一的初始管理员用户名和强密码，以及外部 LLM 与 Neo4j 凭据。用户账户、角色、语料范围、图谱范围和登录会话存放在业务 SQLite 数据库中。密码使用 scrypt 哈希，数据库只保存随机会话令牌的 SHA-256 摘要。管理员可通过系统设置创建和停用用户、分配角色与范围、重置密码。角色包括 `data_admin`、`data_preparer`、`reviewer`、`read_only` 和 `system_admin`。非管理员账户必须配置所需的语料和图谱范围，未配置范围的账户不具备相应范围访问权限。`data_admin` 与 `system_admin` 可跨范围访问。bootstrap 环境变量只在用户表为空时使用，首位管理员就绪后可从部署环境移除，后续账户变更以数据库记录为准。

```sh
docker compose --env-file .env.business -f docker-compose.business.yml up --build -d
```

前端默认绑定 `0.0.0.0:8080`，可通过 Docker 主机地址访问。若部署在反向代理后面，应由外层 TLS 代理终止 HTTPS 并限制访问来源；也应通过宿主机防火墙限制未授权网络。API 不发布宿主机端口，Neo4j 只加入内部 `graph` 网络，业务 SQLite 文件和 PDF 文件保存在 `business_data` 卷中，Neo4j 持久数据保存在 `neo4j_data` 卷中。

部署环境必须把 `BUSINESS_CODE_VERSION` 设置为本次实际发布版本或源码提交修订号，不要保留示例中的空值或填写 `unknown`；未设置或为空时应用还会读取 `VCS_REF`。缺失、空值或 `unknown` 不会阻止 API/worker 启动，导出预览（`POST /api/v1/datasets/export/preview`）仍可返回结果并在 `warnings` 中提示 `production code version must be explicitly configured and cannot be unknown`；但正式导出（`POST /api/v1/datasets/export`）会以 HTTP 422 拒绝，不会生成 manifest 或下载文件。只有设置为非空且非 `unknown` 的实际版本后，manifest 才会记录该代码版本并允许正式导出。开发 Compose 默认注入 `development` 仅用于本地开发，不能作为生产版本。

网络按访问需求拆分：前端和 API 留在现有 `application` 桥接网络；API、worker 与 Neo4j 通过没有默认外部出口的内部 `graph` 网络通信。只有 worker 额外加入专用的非 internal `provider_egress` 桥接网络，用于访问配置的外部 LLM、视觉及嵌入服务；worker 不加入 `application`，API 和前端也不加入 `provider_egress`。该拓扑仅为需要模型出口的进程提供外部连通性，不会给 Neo4j 增加外部出口、宿主机端口或 host 网络。部署方仍须在宿主机防火墙和代理中限制未授权的入站访问，并根据提供方地址、端口及组织策略放行 worker 所需的出站 HTTPS；需要代理时应同时配置转发规则和 DNS，禁止绕过代理的直连出口，不得为了模型访问而公开 Neo4j。

worker 在 `depends_on` 中同时要求 Neo4j 和 business-api 达到 `service_healthy`，因此受支持的 `docker compose up` 冷启动顺序为 Neo4j 健康、API 完成 lifespan 启动与迁移并通过健康检查后，worker 才启动，避免支持的单节点首次启动路径同时执行首次迁移。该顺序约束仅是 Compose 启动编排，不是代码级迁移锁，也不能替代后续对重复或并发迁移安全的处理。

开发与业务 Compose 的 Neo4j 健康检查都使用镜像内已有的 `wget` 和 `jq`，在容器内解析 `NEO4J_AUTH` 认证后向 `http://localhost:7474/db/neo4j/tx/commit` 提交只读 `RETURN 1 AS ok` 查询，并同时校验 HTTP 请求成功、响应 `errors` 为空、列名和结果行符合预期；不启动 `cypher-shell` JVM，也不把端口连通或首页 200 当作健康。认证信息写入权限受限的临时 `wget` 配置并在退出时清理，不进入命令行参数或健康日志；容器变量在 Compose 中转义，避免被宿主环境插值误读。两项检查均设置 `interval: 10s`、`timeout: 5s`、`retries: 12`、`start_period: 30s`，不安装依赖，也不改变现有端口绑定、网络隔离或对外暴露。

业务 API 使用用户名和密码登录，返回的 bearer 会话有时效且可通过退出登录、重置密码或停用用户撤销。角色和数据范围按数据库用户记录读取，不由静态访问令牌决定。登录失败请求按 15 分钟窗口限制为每个来源地址最多 30 次、每个地址与账号组合最多 10 次、每个账号最多 30 次；限速记录持久化在 SQLite，成功登录会重置账号和账号/地址组合的失败计数。生产 Compose 仅信任前端容器转发的 `X-Real-IP`。如果外层还有 TLS 代理，应仅信任已配置的代理网段并由前端代理正确解析客户端地址，否则所有外层客户端会共用同一限速地址。worker 任务并发数由 `BUSINESS_WORKER_CONCURRENCY` 配置，默认 4，范围为 1-16；单个批量页增强任务的页级并发数由 `BUSINESS_PAGE_ENRICHMENT_CONCURRENCY` 配置，默认 2，范围为 1-4。API 容器以非 root 用户运行，文件系统只读，只有 `/data` 持久卷可写。生产环境镜像、Compose 配置与开发热重载配置分离。

## 尚未完成的运行与发布工作

- 将用户与会话存储从单节点 SQLite 迁移到受支持的关系数据库，并补充 MFA、凭据恢复和多设备会话管理流程。当前登录限速为单节点持久实现，尚未完成多副本策略验证。
- 将任务队列迁移到支持多副本的持久化工作流，并完成 worker 重启恢复和可观测的失败重试演练。PDF 登记/文本解析及教师评分仍由 API 请求同步执行；页面视觉增强、文档入图和单轮生成由 SQLite 持久队列异步处理，单节点 worker 并发可配置为 1-16。
- 完善整书 Graphiti 摄取的节流、分块预算和模型故障恢复。摄取已通过后台任务按稳定 chunk ID 处理并可重试，但真实模型空响应、格式错误、全书完成率和队列重启恢复仍需用完整语料验收。
- 为长篇扫描书籍补充续跑验收、区域级图表来源验证和精度抽样。逐页及批量 OCR/图像处理已接入可恢复后台任务；已记录一份 437 页扫描 PDF 完成 437/437 页视觉识别和 140/140 个分块入图，但关系证据的人工复核发现页码错位和宽泛归纳，仍需审计页面状态、失败页及识别结果质量，并建立标注集评估语义蕴含与准确率。测试语料中仍有其他扫描 PDF 页面待识别。
- 将 SQLite 元数据迁移到受支持的关系数据库，将本地 PDF 卷迁移到具备备份与访问策略的对象存储。
- 完成导出历史、撤销/删除流程及目标训练框架读取器 round-trip 验收。系统已有持久导出记录、manifest、哈希校验、有效期、范围过滤和 schema reader 检查；外部框架实读及大规模批次边界仍待验证。
- 完成跨语料授权、数据删除/保留、审计备份恢复、训练框架读取器和目标环境容灾验证。
- 在目标环境使用实际密钥管理与持久卷构建并运行生产 Compose 服务。当前生产镜像和 Compose 定义已提供，但尚未完成目标环境部署及备份恢复演练。

前端已使用锁定版本的官方 OpenUI React 组件和样式实现业务表单、表格、标签、提示、按钮与标签页。官方 Lang Renderer 依赖及组件库适配器已安装，但业务 API 尚未返回 OpenUI Lang 响应，因此生成页仍显示空状态。
