# <Agent display name>: inputs and outputs

**Contents**

<!-- Links to the numbered `##` sections and, nested, to the coded subsections. -->

1. [Session state](#1-session-state)
2. [Inputs](#2-inputs)
   - [IN-<Name>](#in-name)
3. [Outputs](#3-outputs)
   - [OUT-<Name>](#out-name)

## 1. Session state

<!-- The state kept for one session of the agent and read or modified by its tools: when it is
created and discarded, who can see it. One row per element. If there is no state, replace the
section's content with one sentence saying so. -->

<When the state is created and discarded, who sees it.>

| Code | Content | Represents |
| --- | --- | --- |
| `S-<Name>` | <type; initial value or mutability> | <what it represents for the agent's task> |

## 2. Inputs

### Specification

<!-- Structured value: the model name and a JSON listing of its shape, values as
"<type: description>" placeholders. Free-form text: a description of what it contains. Several
values: a list or a table. -->

Model: `<Model>`

```json
{
  "<field>": "<type: description>"
}
```

| Prompt variable | Source |
| --- | --- |
| `<variable>` | <input field, or how it is derived from the inputs, in words> |

### Examples

#### IN-<Name>

<!-- When this class of input occurs, then a concrete, shortened example. -->

```json
{}
```

## 3. Outputs

### Specification

<!-- What the agent answers. If the agent also produces a result through its tools' state,
describe it here as the other kind of output (no example classes for it). -->

Model: `<Model>`

```json
{
  "<field>": "<type: description>"
}
```

### Examples

#### OUT-<Name>

<!-- When this class of output is produced, then a concrete, shortened example. Errors and
degenerate results are not classes. -->

```json
{}
```
