# Save a conversation and continue it

**Reader question:** How does the next request pick up history, and why is there a separate run log?

**Prerequisites:** Complete [the two-turn example](02-core-concepts.md). **Outcome:** Distinguish the two stores, continue the same conversation, and recognize when you need a persistent backend.

## Decide what you are storing

| Data | Storage boundary | Purpose |
|---|---|---|
| Conversation metadata and message history | Database | Let the next model turn see the conversation so far |
| One run's state and output log | RunStore | Subscription replay, stop intent, and recovery evidence |
| Long-term knowledge extracted from conversations | Memory | Product-defined recall and maintenance |

Saving a Session does not mean a browser can replay every streaming frame from a Run. Saving a run log does not mean you have the full conversation history needed for the next model request.

## Try it: continue the same conversation

The [basic example](02-core-concepts.md) uses InMemoryDatabase and already demonstrates reloading the same id in one process. Keep that flow when integrating your product:

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

```python
from flops_agent import Runtime, Query

runtime = Runtime(llm=client, database=database, run_store=run_store)
# Your product assembles client, database, and run_store at startup.
session = await runtime.load_session(session_id, owner_id=authenticated_owner_id)
run = runtime.start(session, Query.text("Continue the previous question."))
async for delivery in run.subscribe():
    consume(delivery)  # Your response or rendering logic
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

```js
import { Query, Runtime } from "flops_agent_js";

const runtime = new Runtime({ llm: client, database, run_store });
// Your product assembles client, database, and run_store at startup.
const session = await runtime.load_session(session_id, { owner_id: authenticated_owner_id });
const run = runtime.start(session, Query.text("Continue the previous question."));
for await (const delivery of run.subscribe()) {
  consume(delivery); // Your response or rendering logic
}
```

</details>
<details>
<summary>Rust</summary>

```rust
use futures::StreamExt;
use flops_agent_rust::{Query, Runtime};

let runtime = Runtime::builder()
    .llm(client)
    .database(database)
    .run_store(run_store)
    .build();
let session = runtime
    .load_session(session_id, authenticated_owner_id, None, true)
    .await?.unwrap();
let run = runtime.start(session, Some(Query::text("Continue the previous question.")), None, None, None)?;
let mut sub = run.subscribe(0).await;
while let Some(delivery) = sub.next().await {
    consume(delivery); // Your response or rendering logic
}
```

</details>
<!-- /lang-tabs -->

The default Runner persists history at execution boundaries; normal requests do not need another whole-Session save. Call `runtime.save_session(session)` when product code edits a conversation outside the framework, or `runtime.patch_session_meta(session, patch)` for surgical metadata updates in the same serialized session I/O lane (available in Python PyPI `0.4.0`, Rust crates.io `0.4.0`, and local `flops_agent_js` source; not yet in published npm `flops_agent_js@0.3.0`). For an edit in the middle of history, use the precise replacement interface rather than expecting a whole-session save to discover arbitrary changes.

## Replace memory with persistent storage

InMemoryDatabase and InMemoryRunStore are reference implementations whose data disappears on process exit. To retain data across restarts, implement and inject your own backends.

Database requires granular operations for metadata reads, ranged message reads, counts, append, truncation, replacement, metadata patches, and session creation. RunStore manages creation, log append, ranged replay, and terminal state. Cross-process stops and recovery require additional capabilities. Consult the [API contract](api_surface.md) for the methods.

In Python and Rust, both protocols use synchronous methods offloaded to worker/blocking threads inside a per-session serialized, cancel-shielded I/O lane; in JavaScript / TypeScript, `Runtime`'s async methods accept both synchronous and Promise-returning `Database` / `RunStore` implementations under the same per-session lock. The framework's per-session lock is not a cross-process database transaction; the backend must still provide appropriate concurrency and consistency. owner_id is a data-addressing parameter, not a substitute for authentication.

Backends with independent message writers may implement the optional
`synchronize_session(session, *, keys=None) -> int` method. `sync_session` delegates
the complete read/modify/write operation to this method, so the adapter can compare
message identities and commit under its own transaction. The adapter owns conflict
handling and returns the persisted count delta. Without this capability, the existing
count-based append/truncate/tail-replacement behavior remains unchanged; it assumes
exclusive history ownership during synchronization.

## Editing and long conversations

Session supports truncation by message id and rewinding by user turn. When an edit could discard later user input, it requires explicit `consent=True` or may raise TruncationNeedsConsent. Confirm the user's intent first, then edit and persist history, and use `runtime.start(session)` to continue when appropriate.

Editing history changes the factual record. Temporarily shortening model input is a different operation; see [controlling input in long conversations](context-window.md).

## Check the result

Send two turns with the same owner_id and session_id, reload, and inspect the messages. Switch owner_id and verify that your backend isolates data as intended. Once you have real persistent storage, restart the process and check that history remains. An in-memory backend should not pass that last test.

## Next steps

Next, read [Recover tasks after a restart](06-recovery.md) to verify how persisted records support recovery after interruption. Do not assume every tool can resume automatically.

## Code evidence

- `src/flops_agent/seams/database.py` (`Database`): the granular Database protocol.
- `src/flops_agent/engine/runtime.py` (`Runtime.load_session`, `Runtime.save_session`, `Runtime.patch_session_meta`): asynchronous loading, saving, and metadata patching.
- `src/flops_agent/seams/run_store.py` (`RunStore`): run-log storage protocol.
- `src/flops_agent/entities/session.py` (`Session.truncate_after`, `Session.truncate_before`): consent checks for history truncation.
