# 业务需求追踪矩阵

来源规格：`spec/llm_training_data_preparation_requirements.md`。

| ID | 类型 | 需求 | 状态 | API | 页面 | 数据契约/模型 | 测试 | 差距 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `FR-01` | functional | 文档登记与解析 | partial | `server/graph_service/business/documents_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/document_store.py` | `server/tests/test_business_documents_api.py` | 整本书 OCR、对象存储和大规模恢复仍待验收 |
| `FR-02` | functional | 图片与图表内容处理 | partial | `server/graph_service/business/documents_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/page_enrichment.py` | `server/tests/test_business_pdf_visual_detection.py` | 已有页级视觉任务和页面预览，区域级引用与全书验收待完成 |
| `FR-03` | functional | 跨文档图谱 | partial | `server/graph_service/business/graph_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/provenance.py` | `server/tests/test_business_graph_ingestion.py`<br>`server/tests/test_business_provenance.py` | 跨书实体消歧、人工合并拆分和整本图谱验收待完成 |
| `FR-04` | functional | 图谱检索 | partial | `server/graph_service/business/graph_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/provenance.py` | `server/tests/test_business_graph_api.py`<br>`server/tests/test_business_provenance.py` | 主题、子图和场景联合检索的覆盖矩阵仍待补齐 |
| `FR-05` | functional | 模拟数据与场景库 | partial | `server/graph_service/business/router.py` | `frontend/src/main.jsx` | `server/graph_service/business/models.py`<br>`server/graph_service/business/repository.py` | `server/tests/test_business_api.py` | 模板审核和差异比较已实现，完整领域单位、引用和跨字段一致性校验待完成 |
| `FR-06` | functional | 问题生成与覆盖 | partial | `server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/generation.py` | `server/tests/test_business_generation_api.py`<br>`server/tests/test_business_worker.py` | 已有目标命中和停止原因，完整覆盖矩阵与按缺口迭代待完成 |
| `FR-07` | functional | Think 生成 | partial | `server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/generation.py`<br>`server/graph_service/business/models.py` | `server/tests/test_business_generation_api.py` | 模板管理、参数 provenance 和逐结论证据校验待增强 |
| `FR-08` | functional | 答案生成 | partial | `server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/generation.py` | `server/tests/test_business_generation_api.py`<br>`server/tests/test_business_provenance.py` | 军事公文模板遵从、引用完整性和无依据断言检查待增强 |
| `FR-09` | functional | 教师评分与偏好数据 | partial | `server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/generation.py` | `server/tests/test_business_generation_api.py` | 独立奖励模型路由和评分校准流程待完成 |
| `FR-10` | functional | 数据审核与导出 | partial | `server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/exports.py` | `server/tests/test_business_generation_api.py` | 批量审核、导出预览和外部训练框架读取验证待扩展 |
| `FR-11` | functional | 可重现性 | partial | `server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/provenance.py`<br>`server/graph_service/business/exports.py` | `server/tests/test_business_provenance.py`<br>`server/tests/test_business_generation_api.py` | 完整不可变证据包快照和所有采样参数记录待完成 |
| `FR-12` | functional | 任务与错误管理 | partial | `server/graph_service/business/jobs_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/jobs.py` | `server/tests/test_business_jobs.py`<br>`server/tests/test_business_worker.py` | 多副本高可用队列、瞬时队列故障恢复和生产恢复演练待完成 |
| `FR-13` | functional | 统一页面规范 | partial | 无 | `frontend/src/openui-runtime.jsx`<br>`frontend/src/styles.css`<br>`frontend/src/main.jsx` | 无 | `frontend/package.json` | 帮助手册页面已增加；无障碍、键盘操作和完整浏览器验收待完成 |
| `FR-14` | functional | B/S 架构与模块化 | partial | `server/graph_service/business/router.py`<br>`server/graph_service/business/auth_router.py` | 无 | 无 | `server/tests/test_api_contracts.py`<br>`server/tests/test_business_auth.py` | 正式环境部署、恢复和对象存储拓扑待完成 |
| `AC-01` | acceptance | PDF 文本与 OCR 页码可定位 | partial | `server/graph_service/business/documents_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/document_store.py`<br>`server/graph_service/business/page_enrichment.py` | `server/tests/test_business_documents_api.py`<br>`server/tests/test_business_pdf_visual_detection.py` | 扫描 PDF 全书验收待完成 |
| `AC-02` | acceptance | 视觉内容保留页码来源 | partial | `server/graph_service/business/documents_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/page_enrichment.py` | `server/tests/test_business_pdf_visual_detection.py` | 区域级引用待完成 |
| `AC-03` | acceptance | 两书跨文档关系可查询 | partial | `server/graph_service/business/graph_router.py` | `frontend/src/main.jsx` | 无 | `server/tests/test_business_graph_ingestion.py`<br>`server/tests/test_business_graph_api.py` | 正式跨书黄金语料和人工消歧待完成 |
| `AC-04` | acceptance | 关系至少有一个来源片段 | partial | `server/graph_service/business/graph_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/provenance.py` | `server/tests/test_business_provenance.py` | 历史图谱迁移和区域来源待完成 |
| `AC-05` | acceptance | 固定场景生成覆盖报告 | partial | `server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/generation.py` | `server/tests/test_business_generation_api.py` | 全图覆盖矩阵待完成 |
| `AC-06` | acceptance | 场景模板生命周期与版本 | partial | `server/graph_service/business/router.py` | `frontend/src/main.jsx` | `server/graph_service/business/repository.py` | `server/tests/test_business_api.py` | 审核和版本差异已实现；完整领域校验和场景实例差异待完成 |
| `AC-07` | acceptance | 模板实例化与字段约束 | partial | `server/graph_service/business/router.py` | `frontend/src/main.jsx` | `server/graph_service/business/models.py`<br>`server/graph_service/business/repository.py` | `server/tests/test_business_api.py` | 完整领域单位和引用校验待完成 |
| `AC-08` | acceptance | 所有页面统一 OpenUI | partial | 无 | `frontend/src/openui-runtime.jsx`<br>`frontend/src/main.jsx` | 无 | `frontend/package.json` | 浏览器辅助技术验收待完成 |
| `AC-09` | acceptance | Think 与答案可审阅 | partial | `server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/generation.py` | `server/tests/test_business_generation_api.py` | 逐条证据展示和模板校验待完成 |
| `AC-10` | acceptance | 四种格式通过读取验证 | partial | `server/graph_service/business/generation_router.py` | 无 | `server/graph_service/business/exports.py` | `server/tests/test_business_generation_api.py` | 目标训练框架实读和大批次边界待完成 |
| `AC-11` | acceptance | 首期仅导出单轮样本 | done | `server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/generation.py`<br>`server/graph_service/business/exports.py` | `server/tests/test_business_generation_api.py` | 无 |
| `AC-12` | acceptance | 审核和证据门禁阻止非法导出 | partial | `server/graph_service/business/generation_router.py` | 无 | `server/graph_service/business/provenance.py` | `server/tests/test_business_generation_api.py`<br>`server/tests/test_business_provenance.py` | 正式审批责任人流程待补充 |
| `AC-13` | acceptance | 任务恢复与导出 manifest | partial | `server/graph_service/business/jobs_router.py`<br>`server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/jobs.py`<br>`server/graph_service/business/exports.py` | `server/tests/test_business_jobs.py`<br>`server/tests/test_business_generation_api.py` | 生产恢复演练待完成 |
| `AC-14` | acceptance | 模拟标记、来源声明和审计贯穿导出 | partial | `server/graph_service/business/generation_router.py` | `frontend/src/main.jsx` | `server/graph_service/business/models.py`<br>`server/graph_service/business/exports.py`<br>`server/graph_service/business/repository.py` | `server/tests/test_business_api.py`<br>`server/tests/test_business_generation_api.py` | 来源禁用导出与删除流程待完成 |
| `AC-15` | acceptance | 浏览器工作流和 API 权限一致 | partial | 无 | `frontend/src/api.js`<br>`frontend/src/main.jsx` | 无 | `server/tests/test_business_api.py`<br>`server/tests/test_business_auth.py`<br>`server/tests/test_api_contracts.py` | 完整角色矩阵、辅助技术检查和跨范围浏览器验收待完成 |

状态含义：`done` 已有实现和测试证据，`partial` 已有部分实现但仍有差距，
`planned` 已规划但尚无实现证据，`future` 属于延期能力。

API、页面和数据契约/模型列按实现路径分类；`无` 表示尚无对应实现路径。

该矩阵由 `scripts/check_business_traceability.py` 校验。
