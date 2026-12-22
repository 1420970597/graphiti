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
| HTML/HTM | `html-structure-v2` | Normalized block-local offsets; `char_start == 0` and `char_end == len(block.text)`. |
| DOCX | `docx-structure-v1` | Normalized block-local offsets; `char_start == 0` and `char_end == len(block.text)`. |
| Markdown | `markdown-structure-v2` | Normalized block-local offsets; `char_start == 0` and `char_end == len(block.text)`. |

Markdown v2 block text removes heading markers and line endings, labels table
cells with column headers, and drops code fences, so raw document offsets cannot
address normalized block text. Markdown v1 (`markdown-structure-v1`) used
document-relative line spans that included markup, fences and line endings.
Stored v1 documents keep that parser version and are not silently reinterpreted;
re-parsing produces v2 block-local locators.

Markdown v2 table parsing emits the header row with `row_index=0` and numbers
data rows sequentially from `1`, matching HTML and DOCX; the delimiter row is not
emitted. Single-column tables, short delimiter cells (`-`, `--`, and optional
alignment colons) and escaped pipes (`\|`) within cells are supported, with
escaped pipes rendered as literal cell text. These table fixes preserve the
Markdown v2 block-local offset contract, so the parser version stays
`markdown-structure-v2`. Stored manifests and source-block snapshots keep their
recorded parser version and are not rewritten; only newly parsed or re-parsed
Markdown documents use the corrected table behavior.

Markdown v2 also normalizes Setext headings, block-quote markers, link display
text, image alt text and list continuation paragraphs, and only treats trailing
`#` runs as ATX heading closers when preceded by whitespace (so headings such as
`# C#` keep the literal trailing hash). Fenced code remains literal, inline code
spans and HTML tags are not rewritten, and table escaping semantics are
unchanged. These fidelity fixes preserve the Markdown v2 block-local offset
contract, so the parser version stays `markdown-structure-v2`. Stored manifests
and source-block snapshots keep their recorded parser version and are not
rewritten; only newly parsed or re-parsed Markdown documents use the corrected
normalization.

Document position for normalized formats remains explicit through `sequence`,
`block_start`/`block_end`, `section_path`, `table_index` and `row_index`. No page
numbers are fabricated for non-PDF formats.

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

## Normalization and coverage

Recursive chunk splitting trims boundary whitespace around sentence/line
fragments and renders separators with normalized newlines. Locator intervals
therefore recover every non-whitespace character of non-boilerplate blocks while
trimmed boundary whitespace may remain uncovered; this is a rendering
normalization, not a coordinate mismatch. Changing Markdown offset semantics
requires a parser-version bump and a regression test; existing assertions on raw
text offsets, normalized block-local offsets, table/code/list blocks and heading
context must be preserved.
