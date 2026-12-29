# Non-PDF Document Locator Contract

This note defines the character-offset and heading-context contract for
`business_core.document_formats` and `business_core.documents`. PDF page parsing
and page excerpts are outside this contract and remain unchanged.

## Character offset spaces

Every `SourceLocator` stores `char_start`/`char_end` as a 0-based, half-open
Python `str` code-point range. The coordinate space is fixed by the parser
version, never mixed within one block snapshot:

| Adapter | Parser version | Coordinate space |
| --- | --- | --- |
| TXT | `plain-text-structure-v1` | Document-relative offsets into the decoded source; `decoded_source[char_start:char_end] == block.text`. |
| DOC (antiword) | `antiword-utf8-structure-v1` | Document-relative offsets into the antiword UTF-8 output; `decoded_source[char_start:char_end] == block.text`. |
| HTML/HTM | `html-structure-v3` | Normalized block-local offsets; `char_start == 0` and `char_end == len(block.text)`. |
| DOCX | `docx-structure-v2` | Normalized block-local offsets; `char_start == 0` and `char_end == len(block.text)`. |
| Markdown | `markdown-structure-v4` | Normalized block-local offsets; `char_start == 0` and `char_end == len(block.text)`. |

Markdown v2 and later block text removes heading markers and line endings,
labels table cells with column headers, and drops code fences, so raw document
offsets cannot address normalized block text. Markdown v1
(`markdown-structure-v1`) used document-relative line spans that included
markup, fences and line endings. Stored v1 documents keep that parser version
and are not silently reinterpreted; re-parsing produces current block-local
locators. Markdown v3 (`markdown-structure-v3`) keeps the v2 block-local offset
contract and changes only table extraction semantics, so stored v2 manifests
and source-block snapshots remain valid as recorded and are not rewritten.
Markdown v4 (`markdown-structure-v4`) keeps the v3 block-local offset contract
and changes only extraction semantics, so stored v1/v2/v3 manifests and
source-block snapshots remain valid as recorded and are not rewritten.

Markdown v2 and later table parsing emits the header row with `row_index=0` and
numbers data rows sequentially from `1`, matching HTML and DOCX; the delimiter
row is not emitted. Single-column tables, short delimiter cells (`-`, `--`, and
optional alignment colons) and escaped pipes (`\|`) within cells are supported,
with escaped pipes rendered as literal cell text. Pipes inside matched inline
code spans (single or multiple backticks) are not cell delimiters, and code span
content is kept literal. Ragged rows keep column alignment: a row shorter than
the header is padded with labeled empty cells (`Header:`), and a cell beyond the
header width is emitted as `column N: value` (one-based) instead of an unlabeled
cell. These table fixes preserve the Markdown block-local offset contract but
change extraction semantics, so the parser version is `markdown-structure-v3`
or later for newly parsed documents. Parser version identifies extraction
semantics, not only locator offset shape. Stored manifests and source-block
snapshots keep their recorded parser version (`markdown-structure-v1`, `-v2`
or `-v3`) and are not rewritten; historical v2 snapshots remain readable and
re-parsing produces v4.

Markdown v2 and later also normalizes Setext headings, block-quote markers,
link display text, image alt text and list continuation paragraphs, and only
treats trailing `#` runs as ATX heading closers when preceded by whitespace (so
headings such as `# C#` keep the literal trailing hash). Fenced code remains
literal and table escaping semantics are unchanged. Markdown v4 additionally
turns leading YAML frontmatter into metadata paragraph blocks (one per
non-empty line, outside the heading outline), resolves full, collapsed,
shortcut and image reference links from their definitions, renders footnote
references and definitions as `[label]` text, and removes embedded HTML tags,
comments and script/style bodies while keeping their text content. Inline code
spans are not rewritten. These fidelity fixes also preserve the Markdown
block-local offset contract. Stored manifests and source-block snapshots keep
their recorded parser version and are not rewritten; newly parsed or
re-parsed Markdown documents use the current `markdown-structure-v4`.

HTML/HTM `html-structure-v3` keeps the block-local offset contract and changes
only extraction semantics: `<title>` metadata, script/style/noscript/template
content and elements marked hidden (`hidden`, `aria-hidden="true"`, inline
`display:none`, `visibility:hidden`/`collapse`, or `content-visibility:hidden`)
never enter body blocks. `content-visibility:none` is not a hidden value and
remains visible. Hidden subtrees closed by valid optional HTML end tags (such
as `li`, `p`, `td`, `th`, `option`, `dt`/`dd` or their parent) end at the
implicit close boundary rather than swallowing following text. Block boundaries
split definition lists (`dt`/`dd`), figures, form controls (`textarea`,
`button`) and disclosure widgets (`summary`), including paragraph boundaries
inside list items; images without alt text leave an inline space placeholder
so adjacent text remains separated; links keep their display text plus the
normalized `href` as `label (href)`, including links wrapping flow, block or
nested table content; and table cells preserve `colspan` as a visible
`[colspan=N]` marker while column headers align to spanned columns. Nested
tables receive their own global `table_index` and are emitted immediately after
the row containing them, so nested cell text never belongs to the parent cell
or row. Stored `html-structure-v2` manifests and source-block snapshots keep
their recorded parser version and are not rewritten; newly parsed or re-parsed
HTML documents use `html-structure-v3`.

Document position for normalized formats remains explicit through `sequence`,
`block_start`/`block_end`, `section_path`, `table_index` and `row_index`. No page
numbers are fabricated for non-PDF formats.

## DOCX parts, headings and relationship boundaries

DOCX `docx-structure-v2` emits body blocks from `word/document.xml` first in
document order (preserving existing body sequences and table indexes), then
extracts supported canonical internal parts in deterministic order:

1. `word/header1.xml`, `word/header2.xml`, ... sorted numerically;
2. `word/footer1.xml`, `word/footer2.xml`, ... sorted numerically;
3. `word/footnotes.xml` (children in XML order);
4. `word/endnotes.xml` (children in XML order);
5. `word/comments.xml` (children in XML order).

Each auxiliary block keeps normalized block-local offsets (`char_start == 0`,
`char_end == len(block.text)`), sequence and block locators, and sets
`locator.part_path` to the actual validated ZIP member name and `locator.part_role`
to `header`, `footer`, `footnote`, `endnote` or `comment`. Body blocks and legacy
stored locators leave both fields unset; serialization omits unset part fields so
prior source snapshots, `source_blocks_sha256`, and stored locator JSON stay
byte-stable.
Typed dataset exports keep both fields end to end: JSONL records carry them in
their locator objects, and GRPO Parquet `grpo.parquet.v9` (as well as historical
`grpo.parquet.v8` artifacts) declares nullable `part_path`/`part_role` columns in
the typed locator struct. Historical `grpo.parquet.v7` artifacts have no such
columns and remain readable; their locators keep the legacy omitted-field shape.
Auxiliary parts continue global `table_index` numbering, preserve paragraph,
list-item and table row order within each part, and never set page fields or
fabricate page numbers. Chunking treats each part as a structure boundary so
chunks and overlap do not merge across body, header, footer, footnote, endnote or
comment parts.

DOCX tables keep row structure through `table_index` and `row_index`. A nested
table receives its own global `table_index` and is emitted immediately after the
row that contains it, so nested cell text is never flattened into the parent cell
text. A row supplies column labels for later rows only when Word marks it with
`w:trPr/w:tblHeader` (an explicit off value such as `w:val="0"` disables the
marker); an unmarked first row is ordinary data.

Paragraph headings in DOCX body and auxiliary parts use only exact supported
paragraph style names: case-insensitive `heading` optionally followed by spaces
or a tab and a single digit `1`..`9` (`Heading1`..`Heading9`). Character styles
such as `Heading1Char`, unsupported prefixes/suffixes and `Heading0`/`Heading10`
are not headings. `w:outlineLvl` values `0`..`8` map to heading levels `1`..`9`;
value `9` denotes body text and is not a heading. Missing, non-integer or
out-of-range outline values are ignored without changing the active heading
ancestors, and invalid levels are never pushed into the heading outline.

Auxiliary extraction reads only exact canonical internal ZIP member names after
the existing package checks (member count, duplicate names, encryption flags,
total size, compression ratio and per-part XML size), and applies the same
safe XML rule rejecting `DOCTYPE`/`ENTITY` declarations. Relationship parts
(`word/_rels/document.xml.rels`) and body header/footer/footnote references are
not used to discover or fetch content: missing relation data does not fabricate
blocks (canonical internal parts are still read), duplicate references or
duplicate relationship entries cannot duplicate blocks, and external or escaping
relationship targets are never followed. Embedded `w:altChunk` content is
rejected with an actionable parse error instead of being silently dropped,
because resolving it would require following relationship targets and parsing
foreign payloads. Unsupported content (images,
drawing/shape modeling, tracked changes, equations, block-level
content controls, non-canonical part names, external targets and per-section/page
header/footer mapping) is not extracted or claimed as complete at registration;
packages with no extractable text in supported locations still fail the existing
no-text check.

## Chunk fragment recovery

Chunk locators stay in the coordinate space of their source block. For a chunk
locator whose `block_start` references a block:

```text
block.text[
    locator.char_start - block.locator.char_start :
    locator.char_end - block.locator.char_start
]
```

must equal the recovered source fragment. For document-relative adapters that
slice also equals `decoded_source[locator.char_start:locator.char_end]`.

Non-heading chunk locators identify body fragments that must appear verbatim in
`chunk.text`. Heading-kind locators are retained as section context for the
chunk and are not required to appear verbatim in `chunk.text`; they must still
recover the heading block text (or a rendered fragment of it) and active heading
locators must be retained for every body block, including overlap fragments.
Chunk text and heading context locators are verified separately.

## Stored source validation

`server/graph_service/business/document_integrity.py` is the shared trust boundary for
stored documents. Besides page identity and chunk digests, it cross-checks locators against
the source blocks they resolve to:

- `kind`, `table_index`, `row_index` and `section_path` of a chunk locator must equal the
  resolved source block's locator (with `section_path` compared to the block's effective
  `section_path or locator.section_path`).
- A block reference without character offsets claims the whole block, so the block text must
  be recoverable from `chunk.text`. Character offsets must recover a non-empty fragment that
  appears in `chunk.text`.
- A page-only locator with character offsets must recover text from the referenced page
  (or its structured text blocks) and that fragment must appear in `chunk.text`. Page-only
  locators without character offsets remain valid for legacy sources.
- Source block IDs are unique, block and chunk sequences are unique and contiguous from
  zero, and each block's locator names its own `sequence`.
- A document with body source blocks must have chunks; blank-page and heading-only documents
  may legitimately have none.

Heading context keeps its exemption from verbatim `chunk.text` only when the recovered
heading fragment is the heading text or a truncated prefix of it and the chunk's rendered
section path shares the heading's section chain. An unrelated heading claim is rejected.

## Normalization and coverage

Recursive chunk splitting trims boundary whitespace around sentence/line
fragments and renders separators with normalized newlines. Locator intervals
therefore recover every non-whitespace character of non-boilerplate blocks while
trimmed boundary whitespace may remain uncovered; this is a rendering
normalization, not a coordinate mismatch. Changing Markdown offset semantics
requires a parser-version bump and a regression test; existing assertions on raw
text offsets, normalized block-local offsets, table/code/list blocks and heading
context must be preserved.
