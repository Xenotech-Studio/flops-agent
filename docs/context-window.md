# Control model input in long conversations

**Reader question:** How can I reduce growing model input without deleting the user's factual record?

**Prerequisites:** Understand [conversation persistence](04-sessions-and-persistence.md). **Outcome:** Distinguish temporary projections from stored summaries and choose a verifiable integration path for your product.

## Choose a strategy first

| Need | Approach | Does it change conversation history? |
|---|---|---|
| Reduce old tool output or keep only needed fields | Read-time projection | It should not |
| Replace a long span of input with a summary | Summary generation, storage, and projection together | Keep original history and store summaries separately |
| Honor an explicit deletion or rewind request | Session editing interfaces | Yes; handle consent and persistence |

The default `Runner.project_messages()` returns history itself. It runs whenever a model request is assembled; it is not an automatic background compaction service.

## Try it: make projection reproducible

Override `project_messages` in a `Runner` (or `RunnerHooks::project_messages` in Rust) and return a new list for this request. This is an integration sketch: your product must implement `project_for_model`; it is not a framework function.

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

```python
from copy import deepcopy
from flops_agent import Runner

class ProductRunner(Runner):
    async def project_messages(self):
        history = deepcopy(self.messages)
        return project_for_model(history)
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

```js
import { Runner } from "flops_agent_js";

class ProductRunner extends Runner {
  async project_messages() {
    const history = structuredClone(this.messages);
    return project_for_model(history);
  }
}
```

</details>
<details>
<summary>Rust</summary>

```rust
use async_trait::async_trait;
use serde_json::{Map, Value};
use flops_agent_rust::{RunnerHooks, Session};

struct ProductHooks;

#[async_trait]
impl RunnerHooks for ProductHooks {
    async fn project_messages(
        &self,
        session: &Session,
        _context: Option<&Value>,
    ) -> Vec<Map<String, Value>> {
        let history = session.messages.clone();
        project_for_model(history)
    }
}
```

</details>
<!-- /lang-tabs -->

A projection should produce the same result for the same input. Start by shortening text fields in old tool results, retaining the corresponding calls, result ids, roles, and ordering. Do not simply take the last N messages: that can separate an assistant tool call from its tool result. A deep copy prevents edits to nested fields from modifying Session.

## Add the storage path when you need summaries

`flops_agent.engine.compaction` (JS: `flops_agent_js/engine/compaction`; Rust: `flops_agent_rust::engine::compaction`) provides components including `ProjectionConfig` (with configurable `user_soft_trim_exempt_field`, defaulting to `"isMeta"` — available in Python PyPI `0.4.0`, Rust crates.io `0.4.0`, and local `flops_agent_js` source; not yet in published npm `flops_agent_js@0.3.0`) and `CompactionPolicy`; `CompactionStore` stores summary records. Your product must still supply the model window size, the summarization model, the permitted write timing, and a persistent backend, then include summaries in request projection.

`flops_agent.engine.stable_compaction` (JS: `flops_agent_js/engine/stable_compaction`; Rust: `flops_agent_rust::engine::stable_compaction`) verifies that history covered by a summary is unchanged before each request. By default it hashes each message's model-visible fields. If your store gives every message an identity and issues a new identity whenever that message's model-visible content changes, pass `identity_field` to `initial_state` / `initial_state_v3` / `initial_state_map`: generations then hash identities only, verification needs no message bodies (or decryption keys), and no content-derived digest is persisted. An identity that is reused for different content defeats this check, so enforce the rule at your single write path. All three runtimes share byte-for-byte compatible v2 content-chain, v3 identity-chain, and `parameters_sha256` digests, plus generation planning (`FrozenConfig`, `choose_recent_boundary`, `plan`, `project`, `reanchor_state`, `rebase_state`) and tool-pair-safe overflow summary folding (`fold_summary_on_context_overflow`).

There is no automatic `Runtime(compaction=True)` switch. This article does not pretend to supply a complete summarization service: without your window and storage constraints, it cannot safely choose which history to cover. Define the covered interval, recent history to retain, summary version, and fallback view before connecting these components.

## Check the result

Project the same history containing tool calls twice. The results should match, and the original Session should remain unchanged field by field. Check that every retained tool result has its matching call, recent user requests remain, and the serialized input meets the target model's requirements. If summarization fails, use your product's conservative fallback view rather than deleting original history.

Character or token estimates do not guarantee provider billing or context validation. Verify that the actual request is accepted and meets your product's input budget.

## Next steps

Next, read [Connect long-term memory](long-term-memory.md). After controlling history in the current request, distinguish conversation history from reusable memory and learn when recall and maintenance occur.

If you want to jump directly to:

- [Add tools to an agent](07-extending.md) — Connect business functions and verify tool calls.
- [Choose an extension point](customize-runner.md) — Customize other runtime policies.

## Code evidence

- `src/flops_agent/engine/runner.py` (`Runner.project_messages`, `Runner._build_request`): projection and request construction.
- `src/flops_agent/engine/compaction.py` (`ProjectionConfig`, `CompactionPolicy`, `build_llm_messages_with_context_projection`): projection configuration and compaction policy components.
- `src/flops_agent/seams/compaction_store.py` (`CompactionStore`): separate summary storage (with matching `CompactionStore` seams in `flops_agent_js` and `flops_agent_rust`).
