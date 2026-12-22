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
- ``MAX_EXPORT_ARTIFACT_BYTES``: at most 64 MiB of serialized artifact per
  export. JSONL writers enforce this while writing, before the bytes are
  validated, retained or returned. Parquet and ZIP writers check the finished
  artifact before retention or response.
- ``MAX_ACTIVE_EXPORTS_PER_ACTOR``: at most 20 active (unarchived, unrevoked,
  unexpired) exports per account.
- ``MAX_RETAINED_EXPORT_BYTES_PER_ACTOR``: at most 512 MiB of active export
  bytes per account. Both quota dimensions are admitted atomically in the same
  SQLite write transaction as the export insert; equivalent retries reuse the
  stored export and never consume quota twice.

Remaining format memory costs
-----------------------------

- JSONL (Alpaca, ShareGPT, DPO): one record is rendered at a time into a single
  ``bytearray`` capped at ``MAX_EXPORT_ARTIFACT_BYTES``; no whole-record list
  or joined string is materialized.
- GRPO Parquet: rows, the Arrow table and the output buffer are still
  materialized. Peak memory is roughly three copies of the bounded row data
  plus PyArrow overhead, and the final artifact is checked against
  ``MAX_EXPORT_ARTIFACT_BYTES``.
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

# Rows fetched per query while selecting authorized samples. Selection keeps
# at most MAX_EXPORT_SAMPLES visible samples in memory regardless of how many
# approved samples exist.
EXPORT_SELECTION_BATCH_SIZE = 256

MAX_ACTIVE_EXPORTS_PER_ACTOR = 20
MAX_RETAINED_EXPORT_BYTES_PER_ACTOR = 512 * 1024 * 1024
