# 业务基础数据模型与迁移契约

本文记录 TODO 1.2 对现有仓储 schema 与 DTO 的审计结果、补齐的版本化/不可变模型契约及兼容边界。实现以现有表为主，不复制已有业务数据表；仅 `Corpus` 增加独立的版本化持久表。

## 1. 审计结果

| 需求对象 | 现有 DTO / 模型 | 现有持久化 | 版本与不可变契约 | 本次处理 |
|---|---|---|---|---|
| `Corpus` | `business_core.documents.CorpusScope` 仅含范围值 | 原仅字符串 `corpus_id`/`group_id` | 无领域、访问策略或版本模型 | 新增 `business_core.data_models.Corpus`（`corpus.v1`，frozen）与 `business_corpora` 迁移 v15，按 `(corpus_id, version)` 追加，触发器禁止改删。 |
| `Document` | `DocumentManifest` / `DocumentResponse` / `StoredDocument`（均 frozen） | `business_documents` JSON 载荷 + 本地原件 | 解析器、分块策略、完整性报告版本与源块/分块摘要 | 保留现有契约与存储；`data_model_contracts.py` 登记 `document.v1` 并支持校验投影。 |
| `DocumentChunk` | `business_core.documents.DocumentChunk`（frozen） | 内嵌于 `DocumentResponse.chunks` | 稳定 `chunk_id`、parser/chunking 版本、文本与 locator 摘要 | 保留现有契约，不改变序列化字段（既有分块 golden digest 保持兼容）。 |
| `EvidenceRef` | `business_core.documents.EvidenceRef`（frozen） | 内嵌于样本证据与图谱 provenance | 文档/分块/解析/分块策略版本与结构化 locator | 保留现有契约与序列化形状，登记 `evidence-ref.v1`。 |
| `ScenarioTemplate` | `models.ScenarioTemplate`（本次冻结） | `scenario_templates`，`(template_id, version)` | `scenario.template.v1`；编辑通过新版本行 | 冻结 DTO，保留既有生命周期列更新与旧载荷兼容行为。 |
| `ScenarioInstance` | `models.ScenarioInstance`（本次冻结） | `scenario_snapshots` 的输入参数/覆盖/差异列 | 版本化实例字段与模板版本绑定 | 冻结 DTO，保留快照触发器与旧记录兼容。 |
| `ScenarioSnapshot` | `models.ScenarioSnapshot`（本次冻结） | `scenario_snapshots` | 单调 `snapshot_version`、pinned template version/graph scope | 冻结 DTO，保留既有不可变触发器。 |
| `DatasetJob` | `models.DatasetTask` + 队列 `business_jobs` | `dataset_tasks` / `business_jobs` | 任务状态与配置快照 | 新增 `business_core.data_models.DatasetJob`（`dataset-job.v1`，frozen），`from_task`/`from_payload` 投影旧任务记录并补齐可选配置默认值；不新建重复任务表。 |
| `Question` | 原仅作为 `DatasetSample` 字段存在 | 内嵌于 `dataset_samples` JSON | 场景/快照/链路/证据绑定 | 新增 `Question`（`question.v1`，frozen）及旧样本载荷投影，不复制样本表。 |
| `Completion` | `CandidateCompletion`（本次冻结）；样本正文/会话字段 | 内嵌于 `dataset_samples` | 逐候选奖励与样本生成阶段 provenance | 新增单轮/多轮 `Completion`（`completion.v1`，frozen）及旧样本/候选投影。 |
| `Rubric` | `business_core.datasets.Rubric`（本次冻结） | 内嵌于样本/导出元数据 | 显式 `version`、可选 `rubric_id`/`rubric_hash` | 冻结 DTO，不改变字段序列化（导出哈希/读取器兼容）。 |
| `Reward` | `business_core.datasets.RewardScore`（本次冻结，导出别名 `Reward`） | 内嵌于候选 `completion.reward` | `reward_model_version`、rubric 引用、teacher scoring、显式 `status`/缺省状态 | 冻结 DTO并导出别名，不改变既有字段和无效评分语义。 |
| `PreferencePair` | 原仅 `DatasetSample.chosen/rejected` 与 DPO metadata | 内嵌于 `dataset_samples` | DPO 人工选择 metadata、completion IDs、理由与审核人 | 新增 `PreferencePair`（`preference-pair.v1`，frozen）及旧 DPO 样本投影；缺失 provenance 时 fail closed。 |
| `DatasetExport` | `exports.DatasetExportManifest`（已 frozen） | `dataset_exports` | 格式/schema 版本、代码版本、manifest 摘要与归档/撤销字段 | 保留现有契约与归档生命周期，登记 `dataset-export.v1`。 |

## 2. 迁移契约

- `BusinessRepository` 迁移版本 15 创建 `business_corpora(corpus_id, version, group_id, schema_version, payload, created_at)` 与索引，并添加 `immutable_business_corpora_update/delete` 触发器。全新数据库和旧数据库都通过同一幂等迁移路径升级，既有表、任务、模板、快照与样本不被改写。
- `Corpus` 版本通过 `BusinessRepository.create_corpus`（仅 v1）与 `create_corpus_version`（递增版本且 `group_id` 不变）追加；历史版本可按版本号回读，列表返回每个语料库最新版本。
- `server/graph_service/business/data_model_contracts.py` 登记全部 14 个对象的契约（schema 版本、模型、存储归属、版本与不可变策略），并提供旧载荷迁移/投影函数：
  - `migrate_dataset_job_payload`：旧 `dataset_tasks` 行或 `DatasetTask` → `DatasetJob`；
  - `migrate_question_payload` / `migrate_completion_payload`：旧单轮样本 JSON（缺少 `schema_version` 等新字段）经 `DatasetSample` 校验后投影到 `Question` / `Completion`；
  - `migrate_preference_pair_payload`：旧 DPO 样本投影到 `PreferencePair`，缺少 chosen/rejected 或人工偏好 provenance 时拒绝而不是伪造。
- 现有 JSON 载荷不批量重写：旧记录继续由现有读取路径兼容解析，新模型通过投影契约使用；避免改变样本修订摘要、文档分块摘要和导出字节。

## 3. 回归覆盖

- `tests/business_core/test_data_models.py`：缺失模型的版本字段、冻结行为、跨字段校验与冻结既有 Rubric/Reward/CandidateCompletion。
- `server/tests/test_business_data_models.py`：14 对象契约登记、旧样本/DPO/任务载荷投影、缺失 provenance 拒绝、Scenario/DatasetTask DTO 冻结、`Corpus` 版本化持久化与触发器、迁移 v15 升级旧库且保留既有模板数据。
- `server/tests/test_business_concurrent_startup.py` 更新架构断言包含 `business_corpora`、相应索引/触发器和迁移版本 15。

## 4. 边界

本次不新增 `Question`/`Completion`/`PreferencePair` 独立业务表或 API，它们继续以现有 `dataset_samples`/`dataset_tasks` 为持久事实源并通过契约投影；不改变导出格式 schema 版本；`DecisionChain`、m×n 组合与链路派生 rubric 等独立 TODO 仍由各自任务实现。
