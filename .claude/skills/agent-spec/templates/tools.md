# <Agent display name>: tools

**Contents**

<!-- Links to the tool sections, which are not numbered. -->

- [T-<Verb>-<Object>: `<tool name>`](#t-verb-object-tool-name)

<!-- Optional: facts common to all tools as the agent sees them (addressing scheme, how errors
reach the agent). Nothing about how the tools are served. -->

<!-- Link to the session state in inputs_outputs.md, or say there is none. -->

The tools read and modify the session state, whose elements (`S-*`) are defined in
[inputs_outputs.md](inputs_outputs.md#1-session-state).

## T-<Verb>-<Object>: `<tool name>`

<What the tool does, in one to three sentences.>

**Input**

| Argument | Type | Description |
| --- | --- | --- |
| `<arg>` | `<type>` | <description> |

**Output**: `<type>`

```
<short example output>
```

**State effect**: <which `S-*` elements are read / modified and how; omit if there is no state>

**Errors**:
- <condition> -> <error message gist>
