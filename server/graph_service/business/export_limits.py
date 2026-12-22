"""Resource bounds for dataset exports.

Dataset exports copy approved samples into an artifact that is both returned to
the caller and retained in the business SQLite database for
``exports.EXPORT_RETENTION`` (7 days), so the same bounds protect request
memory, the response body, and retained storage.

Exact limits
------------

- ``MAX_EXPORT_SAMPLES``: at most 1,000 authorized approved samples are
  selected for one official export (preview or download). The bound applies to
  filterless requests too; selection stops reading after the limit and the
  request is rejected instead of exporting the whole dataset.
- ``MAX_EXPORT_SELECTION_BYTES``: at most 128 MiB of stored sample payload is
  hydrated for one selection. The row bound alone does not bound memory because
  one sample may carry up to ``MAX_STORED_SAMPLE_PAYLOAD_BYTES``; the byte bound
  keeps the 1,000-row selection to a fixed working set. Two times the artifact
  cap leaves room for provenance, evidence and review fields that stay in the
  stored payload but are not rendered into the artifact.
- ``MAX_EXPORT_ARTIFACT_BYTES``: at most 64 MiB of serialized artifact per
  export. JSONL writers enforce this while writing, before the bytes are
  validated, retained or returned. GRPO measures rendered rows and caps its
  Parquet sink while writing. ZIP writers check the finished archive before
  retention or response.
- ``MAX_ACTIVE_EXPORTS_PER_ACTOR``: at most 20 active (unarchived, unrevoked,
  unexpired) exports per account.
- ``MAX_RETAINED_EXPORT_BYTES_PER_ACTOR``: at most 512 MiB of active export
  bytes per account. Both quota dimensions are admitted atomically in the same
  SQLite write transaction as the export insert; equivalent retries reuse the
  stored export and never consume quota twice.

Hydration and selection
-----------------------

``EXPORT_SELECTION_BATCH_SIZE`` rows and ``EXPORT_HYDRATION_BATCH_BYTES``
stored payload bytes bound one buffered page. Selection walks a stable ordered
keyset ``(created_at, sample_id)`` instead of OFFSET across fresh SELECTs, so
approvals that change between pages can neither skip nor duplicate survivors.
A page first reads only identities and stored lengths, then hydrates each
payload with a statement bounded by the remaining byte budget, and every
statement is closed before the caller post-filters a row. A stored payload is
rejected before it is returned or parsed when it exceeds the 8 MiB stored
payload cap, and ``EXPORT_HYDRATION_BATCH_BYTES`` is required to be at least
that cap so one accepted sample always fits an empty page.

Remaining format memory costs
----------------------------

- JSONL (Alpaca, ShareGPT, DPO): one record is rendered at a time into a single
  ``bytearray`` capped at ``MAX_EXPORT_ARTIFACT_BYTES``; no whole-record list
  or joined string is materialized.
- GRPO Parquet: rendered rows are measured and capped at
  ``GRPO_MAX_RENDERED_BYTES`` (128 MiB) before the Arrow table is built, and the
  Parquet sink is capped at ``MAX_EXPORT_ARTIFACT_BYTES`` while writing. Peak
  memory is the rendered budget plus one Arrow table copy plus the capped
  output buffer; the single-row-group writer is unchanged.
- LLaMA-Factory ZIP: the ``data.jsonl`` member is written incrementally and
  capped at ``LLAMAFACTORY_MAX_DATA_BYTES`` (64 MiB) and the archive input at
  ``LLAMAFACTORY_MAX_INPUT_BYTES`` (128 MiB) by the established package
  writer/reader. The deflate buffer and the returned ZIP bytes coexist, so peak
  memory is roughly twice the archive size, and the final archive is checked
  against ``MAX_EXPORT_ARTIFACT_BYTES``.
"""

from __future__ import annotations

MAX_EXPORT_SAMPLES = 1_000
MAX_EXPORT_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_EXPORT_SELECTION_BYTES = 128 * 1024 * 1024

# Sample identities selected per page. Selection keeps at most
# MAX_EXPORT_SAMPLES visible samples in memory regardless of how many approved
# samples exist.
EXPORT_SELECTION_BATCH_SIZE = 256
# Stored payload bytes hydrated per page. Two maximum-size stored samples
# (8 MiB each) fit in one buffer, and the repository requires this to be at
# least MAX_STORED_SAMPLE_PAYLOAD_BYTES so one accepted sample always fits.
EXPORT_HYDRATION_BATCH_BYTES = 16 * 1024 * 1024

MAX_ACTIVE_EXPORTS_PER_ACTOR = 20
MAX_RETAINED_EXPORT_BYTES_PER_ACTOR = 512 * 1024 * 1024
