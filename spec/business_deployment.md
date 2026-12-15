# 业务应用部署基线

该部署基线运行独立 B/S 业务应用，不将 Graphiti 参考 REST API 或 MCP Server 暴露到业务网络。当前实现用于单节点开发和首期验证，SQLite 元数据、Docker 文件卷与单进程 API 不能视为已完成的高可用生产方案。

## 开发环境

开发 Compose 从仓库根目录的 `.llm_config` 读取 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL_ID`，并可选读取 `EMBEDDING_MODEL_ID`、`EMBEDDING_API_KEY`、`EMBEDDING_BASE_URL`。首次配置可复制 `.llm_config.example` 并将权限限制为仅当前用户可读。该文件不进入 Git 或 Docker 构建上下文。外部嵌入模型的向量维度需通过 `EMBEDDING_DIM` 配置，当前测试模型为 4096 维；本地多语言后备模型会补零到此维度。

启动本地容器：

```sh
docker compose -f docker-compose.dev.yml up -d web-dev business-api
```

开发页面绑定 `0.0.0.0:5173`，可通过 Docker 主机地址访问 `http://<host-address>:5173/`。本地开发令牌为 `local-development-token`，只存在于开发 Compose 配置中，因此开发 Compose 应仅运行在受信任网络。图谱服务使用 Graphiti 的 Neo4j 驱动，执行摄取前还要启动集成数据库：

```sh
docker compose -f docker-compose.dev.yml --profile integration up -d neo4j
```

外部嵌入模型未配置时，服务使用缓存于持久卷的本地多语言 FastEmbed 模型。图谱范围会绑定嵌入服务、模型和向量维度；更改配置后必须使用新范围或先迁移已有图谱数据。外部嵌入服务通过 `EMBEDDING_MODEL_ID`、`EMBEDDING_API_KEY` 和 `EMBEDDING_BASE_URL` 配置，当前已验证模型输出为 4096 维。未配置有效外部聊天模型密钥时，PDF 仍可解析并留存在业务库中，但 Graphiti episode 抽取不会成功。API 会保留失败状态，不能把“上传成功”解释为“已入图谱”。扫描页 OCR 和图片描述通过文档页面操作逐页调用外部视觉模型。入图前默认阻止未处理页，只有显式确认跳过后才会仅把当前已提取文本写入图谱。

业务 API 已提供场景版本与快照、文档登记和页级增强、Graphiti 摄取、带来源校验的图谱检索、单轮问题/think/答案生成、教师评分、人工审核、偏好对和 Alpaca/ShareGPT/GRPO/DPO 导出接口。检索接口只报告当前查询返回的实体、关系和来源，不代表全图覆盖率。开发验证使用实际上传的两本公开书籍原页节选、聊天模型、视觉模型和嵌入模型完成了 OCR、分别入图及同范围检索。返回结果包含两份文档来源且没有未验证来源。另对 170 页原书执行整本摄取时，外部模型响应慢且多次返回空响应/格式错误，只完成部分 chunk 后中断。因此只验证了真实来源节选的跨书流程，不能声称整本语料完成或实现穷尽覆盖。

## 部署环境

复制 `.env.business.example` 到未纳入版本控制的部署密钥文件，填入随机生成的 API token、外部 LLM 凭据和 Neo4j 凭据。`BUSINESS_API_TOKENS` 是 JSON 对象，键为 bearer token，值包含 `subject` 和 `roles`，也可包含 `corpus_ids` 与 `graph_scopes` 数组为非管理员分配数据范围。可配置角色为 `data_admin`、`data_preparer`、`reviewer`、`read_only` 和 `system_admin`。未配置范围列表或请求范围不在列表中的普通用户无法访问对应语料或图谱。`data_admin` 与 `system_admin` 可跨范围访问。将 `system_admin` 仅分配给受控操作员。示例中的 `system_admin` token 结构保持兼容，范围受限的制备人员 token 展示在 `.env.business.example` 中。

```sh
docker compose --env-file .env.business -f docker-compose.business.yml up --build -d
```

前端默认绑定 `0.0.0.0:8080`，可通过 Docker 主机地址访问。若部署在反向代理后面，应由外层 TLS 代理终止 HTTPS 并限制访问来源；也应通过宿主机防火墙限制未授权网络。API 不发布宿主机端口，Neo4j 只加入内部网络，业务 SQLite 文件和 PDF 文件保存在 `business_data` 卷中，Neo4j 持久数据保存在 `neo4j_data` 卷中。

所有业务 API 要求 bearer token，未配置 token 映射时请求失败关闭。API 容器以非 root 用户运行，文件系统只读，只有 `/data` 持久卷可写。生产环境镜像、Compose 配置与开发热重载配置分离。

## 尚未完成的运行与发布工作

- 将 token 配置改为部署平台的原生密钥挂载，并确定用户身份提供方、token 轮换和撤销流程。
- 将同步处理迁移到持久任务队列/工作流，支持进度、取消、并发控制、worker 重启恢复和可观测的失败重试。当前单轮生成、教师评分及文档摄取由 API 请求同步执行。
- 将整书 Graphiti 摄取的节流、分块预算和模型故障恢复纳入长任务流程。现有服务可按稳定 chunk ID 重试并在重启时标记中断任务，但整书同步请求在真实模型耗时下不适合批量语料。
- 将逐页 OCR / 图像处理扩展为可恢复后台任务，并为长篇扫描书籍提供续跑、批量调度、区域级图表来源验证和精度抽样。当前测试语料中仍有多本扫描 PDF 的页面未识别。
- 将 SQLite 元数据迁移到受支持的关系数据库，将本地 PDF 卷迁移到具备备份与访问策略的对象存储。
- 增加导出 manifest、导出历史、撤销/删除流程及读取器 round-trip 自动验收。当前格式转换接口和 schema 检查存在，但没有持久导出记录与 manifest。
- 完成跨语料授权、数据删除/保留、审计备份恢复、训练框架读取器和目标环境容灾验证。
- 在目标环境使用实际密钥管理与持久卷构建并运行生产 Compose 服务。当前生产镜像和 Compose 定义已提供，但尚未完成目标环境部署及备份恢复演练。

前端已使用锁定版本的官方 OpenUI React 组件和样式实现业务表单、表格、标签、提示、按钮与标签页。官方 Lang Renderer 依赖及组件库适配器已安装，但业务 API 尚未返回 OpenUI Lang 响应，因此生成页仍显示空状态。
