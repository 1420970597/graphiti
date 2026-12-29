import React from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { FormControl } from '@openuidev/react-ui/FormControl'
import { IconButton } from '@openuidev/react-ui/IconButton'
import { Input } from '@openuidev/react-ui/Input'
import { Label } from '@openuidev/react-ui/Label'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@openuidev/react-ui/Tabs'
import { Tag } from '@openuidev/react-ui/Tag'
import { TextArea } from '@openuidev/react-ui/TextArea'
import { ArrowRight, BookOpenText, FileText, RefreshCw, Search, Upload, X } from 'lucide-react'
import { documentsApi } from '../api.js'
import { CHUNK_STRATEGY_OPTIONS } from '../chunkProfileState.js'
import { formatDisplayDateTime } from '../date-format.js'
import { formatDocumentFileSize } from '../document-formats.js'
import { getExtractionProfileError, getExtractionProfileSave, resolveExtractionProfileView } from '../graph-extraction-profile.js'
import { DOCUMENT_SEARCH_MAX_LENGTH, GRAPH_SEARCH_QUERY_MAX_LENGTH, GRAPH_SCOPE_MAX_LENGTH, nativeMaxLength } from '../input-limits.js'
import { GRAPH_RETRIEVAL_NOTICE, GRAPH_SEARCH_LIMIT_OPTIONS, activeGraphFilterLabels, graphRelationRetrievalMeta, graphRelationSourceSummary, graphScopeOptionLabel, graphSearchResultTruncated } from '../graph-search-state.js'
import { CorrectionStatusTag, GraphEndpointCorrection, canCorrectGraphEndpoints, isRelationCorrectionStale, relationCorrectionState } from '../GraphEndpointCorrection.jsx'
import { GraphEvidenceExcerpt, GraphEvidenceSourceMeta } from '../GraphEvidenceSource.jsx'
import { GraphNeighborhood } from '../GraphNeighborhood.jsx'
import { GraphResolutionDetails, canViewGraphResolution } from '../GraphResolutionDetails.jsx'
import { DEFAULT_PAGE_SIZE, pageRangeLabel, previousPageOffset } from '../pagination.js'

export default function renderDocumentsPage(app) {
  const {
    cancelDocumentUpload,
    cancelJob,
    cancelGraphSearch,
    changeGraphScope,
    changeGraphSearchLimit,
    closeDocumentDetails,
    closeGraphReview,
    createExtractionProfile,
    detailPageOffset,
    documentChunkStrategy,
    documentCorpusIdError,
    documentCorpusIdInput,
    documentCorpusInput,
    documentDetail,
    documentDetailOpen,
    documentDetailState,
    documentDialogOpen,
    documentError,
    documentFormats,
    documentFormatsError,
    documentFormatsLoading,
    documentGraphScopeIdError,
    documentGraphScopeIdInput,
    documentMaxBytes,
    documentPage,
    documentPageItems,
    documentSaving,
    documentSearch,
    documentState,
    documentTab,
    documentUploadProgress,
    documents,
    enrichPages,
    exportPreviewRequest,
    extractionProfileDraft,
    extractionProfileErrors,
    extractionProfileMeta,
    extractionProfileSavingScopes,
    extractionProfileState,
    graphEntityFilter,
    graphFilterCatalog,
    graphQuery,
    graphRelationTypeFilter,
    graphResults,
    graphReviewDialog,
    graphReviewError,
    graphReviewEvidenceState,
    graphReviewNote,
    graphReviewSaving,
    graphReviewSourceStates,
    graphReviewStatus,
    graphScope,
    graphScopeOptions,
    graphSearchEpoch,
    graphSearchLimit,
    graphState,
    handleDocumentCorpusIdChange,
    handleDocumentFileChange,
    handleDocumentGraphScopeIdChange,
    handleDocumentScopeInvalid,
    handleEndpointCorrectionSaved,
    identity,
    identityKey,
    ingestDocument,
    ingestSubmittingIds,
    jobs,
    openDocumentDetails,
    openDocumentDialog,
    openGraphReview,
    page,
    refreshDocumentDetails,
    reloadDocuments,
    reloadExtractionProfile,
    rerunGraphSearch,
    searchGraph,
    selectedDetailPageNumber,
    selectedGraphRelation,
    selectedGraphRelationId,
    setDetailPageOffset,
    setDocumentChunkStrategy,
    setDocumentCorpus,
    setDocumentCorpusInput,
    setDocumentDialogOpen,
    setDocumentSearch,
    setDocumentTab,
    setExportPreview,
    setExportPreviewState,
    setExtractionProfileDraft,
    setGraphEntityFilter,
    setGraphQuery,
    setGraphRelationTypeFilter,
    setGraphReviewNote,
    setGraphReviewSourceStates,
    setGraphReviewStatus,
    setSelectedDetailPageNumber,
    setSelectedGraphRelationId,
    submitGraphReview,
    updateGraphScope,
    uploadDocument,
    visibleDocuments,
  } = app
  const {
    DataTable,
    DocumentDetailView,
    DocumentListRow,
    DocumentRegistrationScopeFields,
    DropdownField,
    EmptyRow,
    ExtractionProfilePanel,
    Field,
    GRAPH_ENTITY_FILTER_OPTIONS_ID,
    GRAPH_FILTER_MAX_LENGTH,
    GRAPH_RELATION_TYPE_FILTER_OPTIONS_ID,
    GRAPH_SCOPE_OPTIONS_ID,
    GraphReviewSourcePreview,
    Modal,
    PAGE_ENRICHMENT_JOB_TYPE,
    PageHeader,
    StatusTag,
    canSubmitGraphReview,
    documentUploadButtonLabel,
    documentUploadProgressLabel,
    getWorkspaceCapabilities,
    navigation,
    shouldRenderGraphReviewDialog,
  } = app

  const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
  const canReviewGraph = capabilities.graphReview
  const canInspectResolution = canViewGraphResolution(identity?.roles ?? [])
  const canCorrectEndpoints = canCorrectGraphEndpoints(identity?.roles ?? [])
  const canManageGraphProfile = capabilities.graphProfileWrites
  const extractionProfileScopeKey = graphScope.trim()
  const extractionProfileView = resolveExtractionProfileView({
    graphScope,
    meta: extractionProfileMeta,
    draft: extractionProfileDraft,
    state: extractionProfileState,
    saving: Boolean(getExtractionProfileSave(extractionProfileSavingScopes, extractionProfileScopeKey)),
    savingScope: extractionProfileScopeKey,
    error: getExtractionProfileError(extractionProfileErrors, extractionProfileScopeKey),
    errorScope: extractionProfileScopeKey,
    canWrite: canManageGraphProfile,
  })
  const graphProfileLocked = extractionProfileView.locked
  const selectedGraphRelationIndex = graphResults?.relations?.findIndex(
    (relation) => relation.uuid === selectedGraphRelation?.uuid,
  ) ?? -1
  const selectedGraphRetrieval = graphRelationRetrievalMeta(
    selectedGraphRelation,
    selectedGraphRelationIndex,
    identity?.roles ?? [],
  )
  const selectedGraphCorrectionState = relationCorrectionState(selectedGraphRelation)
  const selectedGraphCorrectionStale = selectedGraphCorrectionState.stale
  const graphReviewReady = canSubmitGraphReview({
    saving: graphReviewSaving,
    evidenceState: graphReviewEvidenceState,
    sourceStates: graphReviewSourceStates,
    evidence: graphReviewDialog?.evidence ?? [],
    correctionStale: Boolean(graphReviewDialog && isRelationCorrectionStale(graphReviewDialog)),
  })
  const graphReviewDialogSourceSummary = graphRelationSourceSummary(graphReviewDialog)
  return (
    <>
      <PageHeader eyebrow="资料与知识" title="文档与图谱" action={capabilities.documentWrites && <Button variant="primary" iconLeft={<Upload size={16} />} onClick={openDocumentDialog}>登记文档</Button>} />
      <Tabs value={documentTab} onValueChange={setDocumentTab} className="workflow-tabs">
        <TabsList variant="title">
          <TabsTrigger value="documents" text={<>文档 <span className="tab-count">{documentPage.total ?? documentPageItems.length}</span></>} />
          <TabsTrigger value="entities" text="实体与关系" />
          <TabsTrigger value="profile" text="抽取配置" />
        </TabsList>
        <TabsContent value="documents">
          <section className="panel page-panel">
            <div className="toolbar">
              <div className="search-control"><Search size={16} /><Input aria-label="搜索文档" placeholder="按书名、文件名或语料范围搜索" value={documentSearch} onChange={(event) => setDocumentSearch(event.target.value)} maxLength={nativeMaxLength(DOCUMENT_SEARCH_MAX_LENGTH)} /></div>
              <div className="corpus-control"><Label htmlFor="corpus-id">语料范围</Label><Input id="corpus-id" placeholder="全部范围" value={documentCorpusInput} onChange={(event) => setDocumentCorpusInput(event.target.value)} maxLength={nativeMaxLength(GRAPH_SCOPE_MAX_LENGTH)} onKeyDown={(event) => { if (event.key === 'Enter') setDocumentCorpus(documentCorpusInput.trim()) }} /><Button variant="secondary" size="small" onClick={() => setDocumentCorpus(documentCorpusInput.trim())}>应用</Button></div>
              <IconButton icon={<RefreshCw size={16} />} aria-label="重新加载文档" title="重新加载文档" variant="secondary" onClick={() => reloadDocuments()} />
            </div>
            {documentState.error && <Callout variant="danger" title="读取文档失败" description={documentState.error} />}
            <DataTable headers={['文档', '语料 / 图谱范围', '格式 / 内容量', '片段', '处理状态', '操作']}>
              {documentState.loading && <EmptyRow colSpan={6}>正在读取文档登记信息…</EmptyRow>}
              {!documentState.loading && !documentState.error && visibleDocuments.map((document) => <DocumentListRow
                key={document.document_id}
                document={document}
                jobs={jobs}
                canWrite={capabilities.documentWrites}
                submitting={ingestSubmittingIds.has(document.document_id)}
                onOpenDetails={openDocumentDetails}
                onIngest={ingestDocument}
                onCancelJob={cancelJob}
              />)}
              {!documentState.loading && !documentState.error && visibleDocuments.length === 0 && <EmptyRow colSpan={6}>尚无符合条件的文档。</EmptyRow>}
            </DataTable>
            <div className="table-footer">
              <span>{pageRangeLabel({ offset: documentPage.offset, itemCount: documentPageItems.length, total: documentPage.total ?? null })} · 当前页显示 {visibleDocuments.length} 份</span>
              <div className="page-navigation">
                <Button variant="secondary" size="small" disabled={documentPage.offset === 0 || documentState.loading} onClick={() => reloadDocuments(previousPageOffset({ offset: documentPage.offset, pageSize: DEFAULT_PAGE_SIZE }))}>上一页</Button>
                <Button variant="secondary" size="small" disabled={!documentPage.hasMore || documentState.loading} onClick={() => reloadDocuments(documentPage.offset + DEFAULT_PAGE_SIZE)}>下一页</Button>
              </div>
              <span>来源哈希 · 原文定位 · 语料范围隔离</span>
            </div>
          </section>
        </TabsContent>
        <TabsContent value="entities">
          <section className="panel page-panel">
            <form className="toolbar graph-search-toolbar" onSubmit={searchGraph}>
              <Field label="图谱范围"><Input value={graphScope} onChange={(event) => changeGraphScope(event.target.value)} list={GRAPH_SCOPE_OPTIONS_ID} placeholder="选择或输入已授权范围" required maxLength={nativeMaxLength(GRAPH_SCOPE_MAX_LENGTH)} /></Field>
              <Field label="实体、关系或主题"><Input value={graphQuery} onChange={(event) => setGraphQuery(event.target.value)} required minLength={2} maxLength={nativeMaxLength(GRAPH_SEARCH_QUERY_MAX_LENGTH)} placeholder="输入检索主题" /></Field>
              <Button variant="primary" iconLeft={<Search size={15} />} type="submit" disabled={graphState.loading}>{graphState.loading ? '检索中…' : '检索图谱'}</Button>
              {graphState.loading && <Button variant="secondary" type="button" onClick={cancelGraphSearch}>取消检索</Button>}
              <DropdownField label="每页条数" value={String(graphSearchLimit)} onValueChange={(value) => changeGraphSearchLimit(Number(value))} options={GRAPH_SEARCH_LIMIT_OPTIONS} disabled={graphState.loading} />
              <datalist id={GRAPH_SCOPE_OPTIONS_ID}>
                {graphScopeOptions.map((option) => <option key={option.value} value={option.value} label={graphScopeOptionLabel(option)}>{graphScopeOptionLabel(option)}</option>)}
              </datalist>
              <div className="graph-search-filters" role="group" aria-label="图谱检索筛选（可选，精确匹配）">
                <FormControl className="field-control graph-search-filter">
                  <Label htmlFor="graph-entity-filter">实体筛选</Label>
                  <div className="graph-search-filter-control">
                    <Input id="graph-entity-filter" value={graphEntityFilter} onChange={(event) => setGraphEntityFilter(event.target.value)} list={GRAPH_ENTITY_FILTER_OPTIONS_ID} placeholder="选择或输入可见实体 UUID" maxLength={nativeMaxLength(GRAPH_FILTER_MAX_LENGTH)} />
                    <IconButton icon={<X size={14} />} aria-label="清除实体筛选" title="清除实体筛选" variant="tertiary" size="small" type="button" disabled={!graphEntityFilter} onClick={() => setGraphEntityFilter('')} />
                  </div>
                </FormControl>
                <FormControl className="field-control graph-search-filter">
                  <Label htmlFor="graph-relation-type-filter">关系类型筛选</Label>
                  <div className="graph-search-filter-control">
                    <Input id="graph-relation-type-filter" value={graphRelationTypeFilter} onChange={(event) => setGraphRelationTypeFilter(event.target.value)} list={GRAPH_RELATION_TYPE_FILTER_OPTIONS_ID} placeholder="选择或输入可见关系类型" maxLength={nativeMaxLength(GRAPH_FILTER_MAX_LENGTH)} />
                    <IconButton icon={<X size={14} />} aria-label="清除关系类型筛选" title="清除关系类型筛选" variant="tertiary" size="small" type="button" disabled={!graphRelationTypeFilter} onClick={() => setGraphRelationTypeFilter('')} />
                  </div>
                </FormControl>
                <datalist id={GRAPH_ENTITY_FILTER_OPTIONS_ID}>
                  {graphFilterCatalog.entities.map((option) => <option key={option.value} value={option.value} label={option.label}>{option.label}</option>)}
                </datalist>
                <datalist id={GRAPH_RELATION_TYPE_FILTER_OPTIONS_ID}>
                  {graphFilterCatalog.relationTypes.map((option) => <option key={option.value} value={option.value} label={option.label}>{option.label}</option>)}
                </datalist>
              </div>
            </form>
            {graphState.error && <div className="graph-feedback"><Callout variant="danger" title="图谱检索失败" description={graphState.error} /></div>}
            {graphState.cancelled && <div className="graph-feedback"><Callout variant="info" title="检索已取消" description="已中止本次图谱检索，可修改条件后重新检索。" /></div>}
            {graphState.loading && <div className="loading-state">正在检索授权范围内的实体、关系和来源记录…</div>}
            {!graphState.loading && !graphState.error && !graphResults && <div className="empty-state graph-empty-state">输入图谱范围和主题开始检索；结果将显示在本页，可直接修改条件重新检索。</div>}
            {graphResults && <>
              <section className="graph-section graph-results-summary" aria-label="检索结果概览">
                <div className="graph-section-heading"><h2>检索结果</h2><span>修改上方图谱范围或主题可重新检索</span></div>
                <div className="metric-grid compact-metrics">
                  <div className="metric"><span>命中实体</span><strong>{graphResults.entities.length}</strong><small>本次查询返回</small></div>
                  <div className="metric"><span>命中关系</span><strong>{graphResults.relations.length}</strong><small>本次查询返回</small></div>
                  <div className="metric"><span>关联来源片段</span><strong>{graphResults.evidence_count}</strong><small>含 episode 来源记录</small></div>
                  <div className="metric"><span>图谱范围</span><strong>{graphResults.graph_scope}</strong><small>单范围检索</small></div>
                </div>
                {(graphResults.candidate_limit_reached || graphResults.unverified_source_count > 0 || graphSearchResultTruncated(graphResults)) && <div className="graph-result-notices">
                  {graphResults.candidate_limit_reached && <Callout variant="warning" title="检索候选达到上限" description={`已扩展至 ${graphResults.candidate_limit} 个候选，仍有来源校验失败或授权过滤后的结果不足。请缩小图谱范围或调整查询后重试。`} />}
                  {graphResults.unverified_source_count > 0 && <Callout variant="warning" title="部分来源未通过校验" description={`有 ${graphResults.unverified_source_count} 条来源缺少文档记录，或所属图谱/语料范围不匹配，已从结果中省略。`} />}
                  {graphSearchResultTruncated(graphResults) && <Callout variant="info" title="结果达到本次上限" description={`本次最多返回 ${graphResults.search_limit} 条关系，可能还有更多结果未显示。可调大每页条数（最多 25），或缩小图谱范围、实体/关系筛选后重新检索。`} />}
                </div>}
                <div className="graph-query-caption">检索主题：{graphResults.query}</div>
                {activeGraphFilterLabels(graphResults.filters).length > 0 && <div className="graph-applied-filters" role="status">
                  <span>本次筛选：</span>
                  {activeGraphFilterLabels(graphResults.filters).map((label) => <Tag key={label} size="sm" variant="info" text={label} />)}
                </div>}
              </section>
              {graphResults.relations.length > 0 && <section className="graph-section graph-map-section"><div className="graph-section-heading"><h2>关联视图</h2><span>点击关系边，或选择实体后按来源文档定位证据</span></div><GraphNeighborhood entities={graphResults.entities} relations={graphResults.relations} selectedRelationId={selectedGraphRelationId} onSelectRelation={setSelectedGraphRelationId} /></section>}
              {graphResults.entities.length > 0 && <details className="graph-entity-details">
                <summary>命中实体 · {graphResults.entities.length}</summary>
                <div className="graph-entity-list">{graphResults.entities.map((entity, entityIndex) => <article className="graph-entity" key={entity.uuid || `entity-${entityIndex}`}><div><strong>{entity.name || '未命名实体'}</strong><span>{entity.labels.join(' · ') || 'Entity'}</span></div>{entity.summary && <p>{entity.summary}</p>}</article>)}</div>
              </details>}
              <section className="graph-section graph-relations-section">
                <div className="graph-section-heading"><h2>关系证据</h2><span>选择一条查看来源</span></div>
                {graphResults.relations.length > 0 ? <div className="graph-relation-workspace">
                  <div className="graph-relation-list" role="group" aria-label="检索关系">
                    {graphResults.relations.map((relation, relationIndex) => {
                      const retrieval = graphRelationRetrievalMeta(
                        relation,
                        relationIndex,
                        identity?.roles ?? [],
                      )
                      const relationSourceSummary = graphRelationSourceSummary(relation)
                      return <button
                        type="button"
                        className={`graph-relation-option${selectedGraphRelation?.uuid === relation.uuid ? ' is-selected' : ''}`}
                        aria-pressed={selectedGraphRelation?.uuid === relation.uuid}
                        key={relation.uuid || `relation-${relationIndex}`}
                        onClick={() => setSelectedGraphRelationId(relation.uuid)}
                      >
                        <strong>{relation.name}</strong>
                        <span>{relation.source_name || relation.source_node_uuid} → {relation.target_name || relation.target_node_uuid}</span>
                        <small>{relationSourceSummary.label}{retrieval.rankLabel ? ` · ${retrieval.rankLabel}` : ''}</small>
                        {relation.evidence_review && <StatusTag status={relation.evidence_review.status} />}
                        <CorrectionStatusTag relation={relation} />
                      </button>
                    })}
                  </div>
                  {selectedGraphRelation && <article id={`graph-relation-${selectedGraphRelation.uuid}`} className="graph-relation-detail">
                    <div className="graph-relation-heading"><span>{selectedGraphRelation.source_name || selectedGraphRelation.source_node_uuid}</span><ArrowRight size={15} /><strong>{selectedGraphRelation.name}</strong><ArrowRight size={15} /><span>{selectedGraphRelation.target_name || selectedGraphRelation.target_node_uuid}</span></div>
                    {selectedGraphRetrieval.rank !== null && <div className="graph-review-status">
                      <span>{selectedGraphRetrieval.rankLabel}（本次授权可见结果）</span>
                      {selectedGraphRetrieval.scoreLabel && <span title="原始 RRF 融合分数，仅用于本次排序">{selectedGraphRetrieval.scoreLabel}</span>}
                      <span>{GRAPH_RETRIEVAL_NOTICE}</span>
                    </div>}
                    <p>{selectedGraphRelation.fact}</p>
                    {selectedGraphRelation.fact_truncated && <Callout variant="warning" title="关系事实已截断" description="完整事实未载入，不能对其作出完整性复核。" />}
                    <div className="graph-review-row">
                      <div className="graph-review-status">
                        <CorrectionStatusTag relation={selectedGraphRelation} showOriginal />
                        {selectedGraphRelation.evidence_review && <><StatusTag status={selectedGraphRelation.evidence_review.status} />{selectedGraphRelation.evidence_review.stale && <StatusTag status="stale_review" />}<span>{selectedGraphRelation.evidence_review.reviewer} · {formatDisplayDateTime(selectedGraphRelation.evidence_review.updated_at)}{Number.isInteger(selectedGraphRelation.evidence_review.correction_revision) ? ` · 修订 v${selectedGraphRelation.evidence_review.correction_revision}` : ''}</span></>}
                        {selectedGraphCorrectionState.revision > 0 && !selectedGraphCorrectionStale && (!selectedGraphRelation.evidence_review || selectedGraphRelation.evidence_review.stale) && <span className="graph-correction-review-hint">实体端点已修订，需重新复核</span>}
                      </div>
                      {canReviewGraph && selectedGraphCorrectionStale && <span className="graph-correction-review-blocked" role="status">修订已过期，暂不可复核</span>}
                      {canReviewGraph && !selectedGraphCorrectionStale && selectedGraphRelation.evidence.length > 0 && !selectedGraphRelation.fact_truncated && <Button variant="secondary" size="small" onClick={() => openGraphReview(selectedGraphRelation)}>{selectedGraphRelation.evidence_review ? '更新复核' : '复核证据'}</Button>}
                    </div>
                    {selectedGraphCorrectionStale && <Callout
                      variant="warning"
                      title="修订已过期"
                      description={canCorrectEndpoints
                        ? '当前关系修订已过期，禁止复核。请先还原原始识别，再重新检索并复核。'
                        : '当前关系修订已过期，禁止复核。请联系数据管理员或系统管理员还原原始识别。'}
                    />}
                    {selectedGraphRelation.evidence_review?.note && <p className="graph-review-note">复核意见：{selectedGraphRelation.evidence_review.note}</p>}
                    {selectedGraphRelation.evidence_review?.history?.length > 1 && <details className="graph-review-history"><summary>查看 {selectedGraphRelation.evidence_review.history.length} 条复核记录</summary>{selectedGraphRelation.evidence_review.history.map((item) => <div key={`${item.updated_at}-${item.reviewer}-${item.evidence_sha256}-${item.correction_revision}`}><div><StatusTag status={item.status} />{item.stale && <StatusTag status="stale_review" />}<span>{item.reviewer} · {formatDisplayDateTime(item.updated_at)}{Number.isInteger(item.correction_revision) ? ` · 修订 v${item.correction_revision}` : ''}</span></div>{item.note && <p>{item.note}</p>}</div>)}</details>}
                    {canCorrectEndpoints && <GraphEndpointCorrection
                      key={`${identityKey}:${graphResults.graph_scope}:${graphSearchEpoch}:${graphResults.filter_key ?? ''}:${selectedGraphRelation.uuid}:${selectedGraphCorrectionState.revision}:${selectedGraphCorrectionStale ? 'stale' : 'fresh'}`}
                      relation={selectedGraphRelation}
                      relations={graphResults.relations}
                      graphScope={graphResults.graph_scope}
                      roles={identity?.roles ?? []}
                      sessionKey={identityKey}
                      searchKey={`${graphSearchEpoch}:${graphResults.filter_key ?? ''}`}
                      onSaved={handleEndpointCorrectionSaved}
                      onRefreshRequested={() => {
                        void rerunGraphSearch({ preserveRelationId: selectedGraphRelation.uuid })
                      }}
                    />}
                    {canInspectResolution && <p className="graph-correction-origin-note">来源片段下的「归并记录」为入图时的原始归并记录，不随实体修订改变。</p>}
                    {selectedGraphRelation.evidence.map((evidence, evidenceIndex) => <div className="evidence-item" key={evidence.episode_id || `evidence-${evidenceIndex}`}>
                      <div className="evidence-heading">
                        <FileText size={13} />
                        <GraphEvidenceSourceMeta
                          title={evidence.source_title || evidence.document_id || '未关联文档'}
                          pageStart={evidence.page_start}
                          pageEnd={evidence.page_end}
                          locators={evidence.source_locators}
                        />
                        {evidence.document_id && evidence.page_start && <IconButton icon={<BookOpenText size={14} />} aria-label="查看引用原文页" title="查看引用原文页" variant="tertiary" onClick={() => openDocumentDetails(evidence.document_id, evidence.page_start)} />}
                      </div>
                      {canInspectResolution && <GraphResolutionDetails
                        key={`${identityKey}:${graphResults.graph_scope}:${graphResults.filter_key ?? ''}:${selectedGraphRelation.uuid}:${evidence.episode_id}:${evidence.document_id ?? ''}:${evidence.chunk_id ?? ''}`}
                        evidence={evidence}
                        relation={selectedGraphRelation}
                        graphScope={graphResults.graph_scope}
                        roles={identity?.roles ?? []}
                        sessionKey={identityKey}
                      />}
                      <GraphEvidenceExcerpt
                        evidence={evidence}
                        sessionKey={identityKey}
                        roles={identity?.roles ?? []}
                        graphScope={graphResults.graph_scope}
                        relationKey={selectedGraphRelation.uuid}
                        getChunks={documentsApi.getChunks}
                      />
                    </div>)}
                    {selectedGraphRelation.evidence.length === 0 && <div className="muted-copy">当前检索结果没有可读取的来源 episode。</div>}
                  </article>}
                </div> : <div className="empty-state">当前检索没有返回关系。</div>}
              </section>
            </>}
          </section>
        </TabsContent>
        <TabsContent value="profile">
          <ExtractionProfilePanel
            graphScope={graphScope}
            onGraphScopeChange={updateGraphScope}
            extractionProfileDraft={extractionProfileView.draft}
            onExtractionProfileDraftChange={setExtractionProfileDraft}
            extractionProfileMeta={extractionProfileView.meta}
            extractionProfileState={extractionProfileView.state}
            extractionProfileSaving={extractionProfileView.saving}
            extractionProfileError={extractionProfileView.error}
            extractionProfileReady={extractionProfileView.ready}
            extractionProfileCanSubmit={extractionProfileView.canSubmit}
            canManageGraphProfile={canManageGraphProfile}
            graphProfileLocked={graphProfileLocked}
            sessionKey={identityKey}
            onReload={reloadExtractionProfile}
            onSubmit={createExtractionProfile}
          />
        </TabsContent>
      </Tabs>
      {documentDetailOpen && <Modal
        title={documentDetail?.title || documentDetail?.file_name || '文档详情'}
        className="document-detail-modal"
        onClose={closeDocumentDetails}
      >
        {documentDetailState.loading && !documentDetail && <div className="loading-state">正在读取文档详情与页面内容…</div>}
        {documentDetailState.error && <div className="detail-error-row"><Callout variant="danger" title="文档详情不可用" description={documentDetailState.error} /><Button variant="secondary" size="small" onClick={() => refreshDocumentDetails()}>重试</Button></div>}
        {documentDetail && <DocumentDetailView
          document={documentDetail}
          loading={documentDetailState.loading}
          pageOffset={detailPageOffset}
          onPageOffsetChange={setDetailPageOffset}
          selectedPageNumber={selectedDetailPageNumber}
          onSelectedPageChange={setSelectedDetailPageNumber}
          onRefresh={() => refreshDocumentDetails()}
          enrichmentJobs={jobs.filter((job) => job.job_type === PAGE_ENRICHMENT_JOB_TYPE && job.document_id === documentDetail.document_id)}
          onCancelJob={cancelJob}
          onEnrichPages={enrichPages}
          onLoadPageImage={documentsApi.pageImage}
          canWrite={capabilities.documentWrites}
          canManageExportPolicy={capabilities.exportRevoke}
          canManageDeletionRequest={capabilities.deletionRequest}
          onExportPolicySaved={() => {
            exportPreviewRequest.current += 1
            setExportPreview(null)
            setExportPreviewState({ loading: false, error: '' })
          }}
        />}
      </Modal>}
      {capabilities.documentWrites && documentDialogOpen && <Modal title="登记文档" onClose={() => setDocumentDialogOpen(false)} closeDisabled={documentSaving}>
        <form className="form-grid" onSubmit={uploadDocument}>
          <Field label="文档文件"><Input name="file" type="file" accept={documentFormats.join(',')} disabled={documentFormatsLoading || !documentFormats.length} onChange={handleDocumentFileChange} required /></Field>
          <p className="secondary-text">单文件上限 {formatDocumentFileSize(documentMaxBytes)}；超过上限的文件会在选择或提交时提示，不会读取文件内容。</p>
          <Field label="书名"><Input name="title" maxLength={500} placeholder="文档标题" /></Field>
          <Field label="作者"><Input name="author" maxLength={500} placeholder="作者或编者" /></Field>
          <Field label="公开来源 URL"><Input name="source_url" type="url" maxLength={2000} placeholder="https://（可选）" /></Field>
          <Field label="来源与权利说明"><Input name="authorization_note" maxLength={2000} placeholder="记录来源、权利或授权信息（可选）" /></Field>
          <Field label="用途说明"><Input name="usage_note" maxLength={2000} placeholder="记录使用范围、场景或用途限制（可选）" /></Field>
          <DocumentRegistrationScopeFields
            corpusIdError={documentCorpusIdError}
            graphScopeIdError={documentGraphScopeIdError}
            corpusIdInputRef={documentCorpusIdInput}
            graphScopeIdInputRef={documentGraphScopeIdInput}
            onCorpusIdChange={handleDocumentCorpusIdChange}
            onGraphScopeIdChange={handleDocumentGraphScopeIdChange}
            onScopeInvalid={handleDocumentScopeInvalid}
          />
          <details className="advanced-fields"><summary>分块参数</summary>
            <div className="form-grid">
              <DropdownField label="分块策略" name="chunking_strategy_version" value={documentChunkStrategy} onValueChange={setDocumentChunkStrategy} options={CHUNK_STRATEGY_OPTIONS} disabled={documentSaving} required />
              <div className="form-two-col">
                <Field label="目标最小块长度"><Input name="chunk_min_characters" type="number" min="0" max="32000" step="1" defaultValue="800" required /></Field>
                <Field label="单块最大字符数"><Input name="chunk_max_characters" type="number" min="256" max="32000" step="1" defaultValue="4000" required /></Field>
                <Field label="相邻块重叠字符数"><Input name="chunk_overlap_characters" type="number" min="0" max="16000" step="1" defaultValue="400" required /></Field>
              </div>
            </div>
          </details>
          {documentFormatsError && <Callout variant="danger" title="文档格式列表不可用" description={documentFormatsError} />}
          {documentSaving && documentUploadProgress && <Callout variant="info" title={documentUploadProgress.phase === 'processing' ? '服务器处理中' : '正在上传'} description={documentUploadProgressLabel(documentUploadProgress)} />}
          {documentError && <Callout variant="danger" title="无法上传" description={documentError} />}
          <div className="modal-actions">{documentSaving
            ? <Button variant="secondary" type="button" onClick={cancelDocumentUpload}>取消上传</Button>
            : <Button variant="secondary" type="button" onClick={() => setDocumentDialogOpen(false)}>取消</Button>}<Button variant="primary" type="submit" disabled={documentSaving || documentFormatsLoading || !documentFormats.length}>{documentSaving ? documentUploadButtonLabel(documentUploadProgress) : '上传并解析'}</Button></div>
        </form>
      </Modal>}
      {shouldRenderGraphReviewDialog('documents', graphReviewDialog) && <Modal
        title="复核关系证据"
        description="核对关系事实与来源片段，并对照原始页面与来源定位。"
        className="graph-review-modal"
        onClose={() => { if (!graphReviewSaving) closeGraphReview() }}
        closeDisabled={graphReviewSaving}
      >
        <form className="form-grid" onSubmit={submitGraphReview}>
          <div className="graph-review-fact"><strong>{graphReviewDialog.name}</strong><p>{graphReviewDialog.fact}</p><span>{graphReviewDialogSourceSummary.label} · {graphResults?.graph_scope}</span></div>
          {graphReviewEvidenceState.loading && <div className="loading-state">正在读取完整来源分块…</div>}
          {graphReviewEvidenceState.error && <Callout variant="danger" title="完整来源不可用" description={graphReviewEvidenceState.error} />}
          <div className="graph-review-evidence">
            <h3>来源片段 · {graphReviewDialog.evidence.length}</h3>
            {graphReviewDialog.evidence.map((evidence) => <GraphReviewSourcePreview
              key={evidence.episode_id}
              evidence={evidence}
              onLoadPageImage={documentsApi.pageImage}
              onStateChange={(state) => setGraphReviewSourceStates((current) => ({
                ...current,
                [evidence.episode_id]: state,
              }))}
            />)}
          </div>
          <DropdownField label="复核结论" value={graphReviewStatus} onValueChange={setGraphReviewStatus} options={[{ value: 'supported', label: '证据支持' }, { value: 'partially_supported', label: '部分支持' }, { value: 'unsupported', label: '证据不支持' }]} />
          <Field label={graphReviewStatus === 'supported' ? '复核意见' : '复核意见（必填）'}><TextArea value={graphReviewNote} onChange={(event) => setGraphReviewNote(event.target.value)} rows={3} maxLength={2000} required={graphReviewStatus !== 'supported'} placeholder="记录关系事实与来源证据的对应情况" /></Field>
          {graphReviewError && <Callout variant="danger" title="复核未保存" description={graphReviewError} />}
          <div className="modal-actions">
            <Button variant="secondary" type="button" disabled={graphReviewSaving} onClick={closeGraphReview}>取消</Button>
            <Button variant="primary" type="submit" disabled={graphReviewSaving || !graphReviewReady}>{graphReviewSaving ? '保存中…' : '保存复核'}</Button>
          </div>
        </form>
      </Modal>}
    </>
  )
}
