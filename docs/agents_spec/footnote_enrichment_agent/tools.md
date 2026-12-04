# Footnote Enrichment Agent: tools

**Contents**

- [T-Get-Element-Content: `get_element_content`](#t-get-element-content-get_element_content)
- [T-Extract-Paragraph-Citation: `extract_paragraph_citation`](#t-extract-paragraph-citation-extract_paragraph_citation)
- [T-Extract-Whole-Paragraph: `extract_whole_paragraph`](#t-extract-whole-paragraph-extract_whole_paragraph)
- [T-Extract-Figure: `extract_figure`](#t-extract-figure-extract_figure)
- [T-Extract-Equation: `extract_equation`](#t-extract-equation-extract_equation)
- [T-Set-Footnote-Title: `set_footnote_title`](#t-set-footnote-title-set_footnote_title)

All components are addressed by **paths**: `/sections/<id>/<id>/...` or `/footnotes/<id>/...`,
made of component ids only, as listed in the tree of contents in the user prompt. An unknown path
makes every tool fail with `Component not found in the document: <path>`. A tool error is
returned to the agent, which can correct the call.

The tools read and modify the session state, whose elements (`S-*`) are defined in
[inputs_outputs.md](inputs_outputs.md#1-session-state). Each tool lists its **State effect**.

## T-Get-Element-Content: `get_element_content`

Renders a readable element of the cited document as plain text, so that the agent can decide what
to extract.

**Input**

| Argument | Type | Description |
| --- | --- | --- |
| `path_to_element` | `str` | Path of a `Paragraph`, `Figure` or `MathExpression`. |

**Output**: `str`, depending on the element type:

```
# Paragraph: text as on paper, citations grouped as "[2, 3]", inline math as "$...$"
The two most commonly used attention functions are additive attention [2], and dot-product
(multiplicative) attention. ... except for the scaling factor of $1 / sqrt(d)$.

# Figure: caption and subfigures with their ids
Caption: A diagram illustrating the architecture of the Transformer model.
Subfigures:
	ImgSubfigure (id: subfigure_1): The multi-head attention mechanism.
	TableSubfigure (id: subfigure_2): Hyperparameters of the model.

# MathExpression
Format: LaTeX
Expression: \mathrm{Attention}(Q, K, V) = \mathrm{softmax}(QK^T / \sqrt{d_k}) V
```

**State effect**: reads `S-Cited-Document`.

**Errors**:
- The element is a `Section` or a `List` -> its content cannot be read; read the elements it
  contains instead (paths from the tree of contents).

## T-Extract-Paragraph-Citation: `extract_paragraph_citation`

Extracts the fragment of a paragraph between two text anchors as a new paragraph. Inline
references and math expressions inside the fragment are kept as components, not as text.

**Input**

| Argument | Type | Description |
| --- | --- | --- |
| `path_to_paragraph` | `str` | Path of the paragraph. |
| `begin_anchor` | `str` | Text the fragment starts with, copied verbatim from `T-Get-Element-Content`. |
| `end_anchor` | `str` | Text the fragment ends with, copied verbatim. |

Each anchor is located by its longest common substring with the rendered paragraph; at least
`min_citation_match_threshold` of the anchor must match.

**Output**: `None`

**State effect**: reads `S-Cited-Document`; appends the fragment paragraph with the paragraph's
path to `S-Extracted-Components`.

**Errors**:
- The path is not a paragraph.
- An anchor shares no text with the paragraph, or matches below the threshold -> the message
  lists the matched and unmatched parts of the anchor and the closest text in the paragraph.

## T-Extract-Whole-Paragraph: `extract_whole_paragraph`

Extracts an entire paragraph; preferred over `T-Extract-Paragraph-Citation` when the whole
paragraph is relevant.

**Input**

| Argument | Type | Description |
| --- | --- | --- |
| `path_to_paragraph` | `str` | Path of the paragraph. |

**Output**: `None`

**State effect**: reads `S-Cited-Document`; appends a copy of the paragraph with its path to
`S-Extracted-Components`.

**Errors**:
- The path is not a paragraph.

## T-Extract-Figure: `extract_figure`

Extracts a figure with its caption and all or selected subfigures (images or tables).

**Input**

| Argument | Type | Description |
| --- | --- | --- |
| `path_to_figure` | `str` | Path of the figure. |
| `subfigures_ids` | `list[str] \| None` | Ids of the subfigures to keep (as shown by `T-Get-Element-Content`); `None` keeps all. |

**Output**: `None`

**State effect**: reads `S-Cited-Document`; appends a copy of the figure, keeping its
`component_id`, with its path to `S-Extracted-Components`.

**Errors**:
- The path is not a figure.
- Some subfigure ids do not exist -> the message lists the invalid and the existing ids.

## T-Extract-Equation: `extract_equation`

Extracts a standalone (displayed) equation, i.e. a `MathExpression` placed directly in a section.
Inline math is extracted together with its paragraph.

**Input**

| Argument | Type | Description |
| --- | --- | --- |
| `path_to_equation` | `str` | Path of the math expression. |

**Output**: `None`

**State effect**: reads `S-Cited-Document`; appends a copy of the equation, keeping its
`component_id`, with its path to `S-Extracted-Components`.

**Errors**:
- The path is not a math expression.

## T-Set-Footnote-Title: `set_footnote_title`

Sets the title of the footnote. Meant to be called once the content is established; the title
describes the footnote's role in explaining the citation (e.g. `Description of additive attention
mechanism`), not the cited paper's title.

**Input**

| Argument | Type | Description |
| --- | --- | --- |
| `title` | `str` | The footnote title. |

**Output**: `None`

**State effect**: overwrites `S-Footnote-Title`.

**Errors**: none.
