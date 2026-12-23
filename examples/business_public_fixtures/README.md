# Public synthetic business fixtures

Reusable, fully fictional acceptance inputs for the business document pipeline.
Everything describes **Halcyon Ridge Observatory**, an invented civilian
observatory and museum in the invented town of Brackwater Hollow. No real
institution, person, corpus, customer record, or privacy-sensitive data is used,
and no third-party text is copied.

The package renders deterministic PDFs with PyMuPDF from the authored source in
`content.py`. It adds no dependency: PyMuPDF is already part of the development
and business extras.

## Artifacts

Running the builder writes these files plus `manifest.json`:

| Artifact | What it exercises |
| --- | --- |
| `documents/gallery_plaque.pdf` | Short selectable-text passage. Shares entities with the archive note. |
| `documents/archive_note.pdf` | Second short passage, linked to the first through the same invented entities. |
| `documents/collection_transfer_ledger.pdf` | Real ruled table drawn with lines and cells, plus prose. |
| `documents/visitor_chart.pdf` | Labeled bar chart with axis labels, values, and a caption. |
| `documents/accession_scan.pdf` | Raster-only one-page scan: a rendered image with no text layer. |
| `requests/scenario_template.json` | Valid `ScenarioTemplateCreate` request. |
| `requests/scenario_instance.json` | Valid `ScenarioInstanceCreate` request referencing the template. |
| `requests/scenario_template_rejected_dangling_reference.json` | Template request that names an undefined force id and must be rejected. |

`manifest.json` is the source declaration: for every artifact it records a
stable identity, media type, byte size, SHA-256 digest of the artifact, and the
SHA-256 digest of the authored source value that produced it. The set-level
declaration states the fictional origin of the content.

## Build

From the repository root, inside the development container:

```bash
python -m examples.business_public_fixtures
```

The default output directory is `output/business_public_fixtures`, which is
gitignored. For each rebuild, pass `--output-dir` with a new or empty directory.
The builder rejects existing contents and a symbolic link as the output directory.

## Determinism

The build is byte-for-byte reproducible in the same environment:

- PDF metadata (title, author, creator, producer, creation and modification
  dates) is fixed; no wall-clock timestamp or random value is written.
- The PDF trailer `/ID` is kept stable (`no_new_id`), because PyMuPDF otherwise
  generates a fresh random ID on every save.
- Identities come from the fixture set and artifact names, not from build time.
- JSON is written with sorted keys and a fixed indentation.

The generated PDFs are therefore **not checked in**: they are rebuilt from
source instead of committing binaries.

## The raster scan

`accession_scan.pdf` is a genuine raster-only page. `render_scan_raster()`
draws the authored `SCAN_LINES` on a temporary page and rasterizes it to PNG;
`render_raster_scan()` embeds that PNG as the only content of a new page. The
controlled transcription used in acceptance is `scan_transcription()`, which is
the same authored source, so the renderer and the expected transcription cannot
drift apart. The page has no selectable text, no fonts, and one embedded image:
without OCR it stays `ocr_status="pending"` / `image_status="unresolved"` and
produces no chunks.

## Scenario requests

The two accepted requests validate against the existing server DTOs
(`graph_service.business.models.ScenarioTemplateCreate` and
`ScenarioInstanceCreate`). The instance references the template by its stable
UUID and version. The rejected request is intentionally invalid: its
`initial_situation.force_ids` names `restoration-team`, which no force defines,
so the existing scenario validator rejects it with an "unknown force ids"
error.

## Acceptance

`server/tests/test_business_public_fixtures.py` builds the set twice, checks
byte-for-byte reproducibility and declared digests, parses every PDF through
`business_core.parsers.PyMuPdfPageParser`, builds source blocks and chunks,
proves the raster page has no selectable text and stays pending without OCR,
enriches it with a test-only controlled response bound to the real rendered PNG
digest (attributing a model id through page, block, and chunk provenance), and
validates the scenario requests with the server DTOs.

## Limits

These are synthetic inputs, not model-quality evidence. They do not represent a
real book corpus, real OCR, a graph run, a business approval, or production
acceptance, and they do not replace the signed release acceptance in TODO 9.2.
