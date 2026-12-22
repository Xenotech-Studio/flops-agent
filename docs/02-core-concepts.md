# How a user question is answered

After running [your first app](01-quick-start.md), follow one user question through the system: how input arrives, how the model calls tools, and how the response reaches the user. Runtime, Session, Query, and Run each appear where they take part in that flow.

## The question enters a conversation

When a user sends a message, the product calls `runtime.load_session(...)` with the conversation and owner identifiers to obtain its Session. The Session holds earlier messages so this turn can continue the conversation.

The product wraps the new input in `Query.text(text)`. A Query carries the input for this turn; the product still needs to pass it to Runtime to begin generating a response.

## Runtime starts the response

Runtime is usually assembled at product startup with the LLM module, tools, and storage configuration. The product calls `runtime.start(session, query)` to pass it the existing conversation and new question.

The call immediately returns a Run and advances execution in the background. The Run tracks this turn’s id, state, and output events; the product uses it to subscribe to progress, wait for the result, or request a stop. The Session continues to hold the conversation for later questions.

## The model answers and calls tools when needed

The Runner behind the Run adds the user input to the conversation and builds a model request from the message history and tool descriptions. The model can answer directly or request a tool call. Requests go through the LLM module supplied as `llm`; when integrating a service, replace the scripted stand-in with a real LLM module as described in [Connect your own model](connect-model.md).

When a tool is needed, Runner dispatches it, writes the result back to the conversation, and passes it to the model for further processing. One user question can therefore involve several model calls before the response is complete. If an Agent is connected, it can also supply identity, instructions, and memory; a first integration can use the default Runner without configuring an Agent.

Register tools through `tools` (or `ToolRegistry` in Rust) and replace the demo with your own business functions, as shown in [Give your agent a tool](07-extending.md); calls are handled by `executor`, which can remain a local executor or become a product-supplied remote adapter to suit deployment. When product policy needs to change the loop, configure a Runner subclass through `runner` (or a `RunnerHooks` factory in Rust), as described in [Put product policy at the right extension point](customize-runner.md).

For long-term memory, connect the optional `memory` on Agent to recall relevant content for model requests and schedule maintenance after normal completion; the product implements recall, maintenance, and storage, as described in [Connect long-term memory](long-term-memory.md).

## Output streams back during execution

As the model and tool loop advances, Runner turns output into events and sends them to the Run. The product receives events through `run.subscribe()` and presents text and progress to the user without waiting for the whole turn to finish.

For a browser client, the product also supplies an HTTP streaming endpoint and handles rendering. A subscription receives output while the Run tracks execution; one Run can have several subscribers or temporarily have none. The RunStore connected through `run_store` saves run logs and state; replace it with a persistent implementation when these records must survive a restart, as described in [Save a conversation and continue it](04-sessions-and-persistence.md).

## The turn ends and the conversation keeps its history

During execution and finalization, Runner writes conversation changes to the configured Database. Connect it through `database` and use a persistent backend when the product must retain conversations across restarts. After normal completion, `await run.wait()` returns `done`, allowing the product to finish waiting for this turn.

When the user asks another question, the product reloads the Session with the same conversation and owner identifiers, retrieves the existing messages, and starts a new Run for the new input. Each turn has its own execution state while sharing the same conversation history.

## Try it: two turns in one conversation

Run the example below in your chosen SDK environment. It uses a deterministic offline model to record a name and then send a second input in the same conversation.

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

Save as `two_turns.py` and run `python two_turns.py` in your virtual environment.

```python
import asyncio
from flops_agent import Runtime, InMemoryDatabase, Query, TextStreamChunk

class ScriptedLLM:
    def __init__(self, replies):
        self._replies = list(replies)
        self._turn = 0

    async def acompletion(self, **kwargs):
        text = self._replies[self._turn] if self._turn < len(self._replies) else ""
        self._turn += 1
        async def stream():
            yield TextStreamChunk(text=text)
        return stream()

async def main():
    runtime = Runtime(
        llm=ScriptedLLM([
            "I have recorded your name.",
            "Hello, Ming.",
        ]),
        database=InMemoryDatabase(),
    )
    for text in ["My name is Ming", "Please use my name"]:
        session = await runtime.load_session("demo", owner_id="local-user")
        run = runtime.start(session, Query.text(text))
        async for delivery in run.subscribe():
            print(delivery.event)
        print("Status:", (await run.wait()).value)
    session = await runtime.load_session("demo", owner_id="local-user")
    print("History roles:", [m["role"] for m in session.messages])

asyncio.run(main())
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

Save as `two_turns.mjs` and run `node two_turns.mjs`.

```js
import { InMemoryDatabase, Query, Runtime, TextStreamChunk } from "flops_agent_js";

const replies = ["I have recorded your name.", "Hello, Ming."];
let turn = 0;
const llm = {
  async acompletion() {
    const text = replies[turn++] ?? "";
    async function* stream() { yield new TextStreamChunk({ text }); }
    return stream();
  },
};

const runtime = new Runtime({ llm, database: new InMemoryDatabase() });
for (const text of ["My name is Ming", "Please use my name"]) {
  const session = await runtime.load_session("demo", { owner_id: "local-user" });
  const run = runtime.start(session, Query.text(text));
  for await (const delivery of run.subscribe()) {
    console.log(delivery.event);
  }
  console.log("Status:", await run.wait());
}
const session = await runtime.load_session("demo", { owner_id: "local-user" });
console.log("History roles:", session.messages.map((m) => m.role));
```

</details>
<details>
<summary>Rust</summary>

```rust
use std::sync::{atomic::{AtomicUsize, Ordering}, Arc};
use async_trait::async_trait;
use futures::{stream, StreamExt};
use serde_json::{Map, Value};
use flops_agent_rust::{
    ChunkStream, InMemoryDatabase, LLMStreamClient, LlmError,
    Query, Runtime, StreamChunk, TextStreamChunk,
};

struct ScriptedLLM { replies: Vec<&'static str>, turn: AtomicUsize }

#[async_trait]
impl LLMStreamClient for ScriptedLLM {
    async fn acompletion(&self, _req: Map<String, Value>) -> Result<ChunkStream, LlmError> {
        let idx = self.turn.fetch_add(1, Ordering::SeqCst);
        let text = self.replies.get(idx).copied().unwrap_or("").to_string();
        Ok(Box::pin(stream::iter(vec![Ok(StreamChunk::Text(TextStreamChunk { text }))])))
    }
}

#[tokio::main]
async fn main() {
    let llm = Arc::new(ScriptedLLM {
        replies: vec!["I have recorded your name.", "Hello, Ming."],
        turn: AtomicUsize::new(0),
    });
    let runtime = Runtime::builder()
        .llm(llm)
        .database(Arc::new(InMemoryDatabase::new()))
        .build();
    for text in ["My name is Ming", "Please use my name"] {
        let session = runtime.load_session("demo", "local-user", None, true).await.unwrap().unwrap();
        let run = runtime.start(session, Some(Query::text(text)), None, None, None).unwrap();
        let mut sub = run.subscribe(0).await;
        while let Some(delivery) = sub.next().await {
            println!("{:?}", delivery.event);
        }
        println!("Status: {}", run.wait().await.as_str());
    }
    let session = runtime.load_session("demo", "local-user", None, true).await.unwrap().unwrap();
    let roles: Vec<_> = session.messages.iter().filter_map(|m| m.get("role")).collect();
    println!("History roles: {:?}", roles);
}
```

</details>
<!-- /lang-tabs -->

Both runs should end in `done`. The final history roles should contain two pairs of `user` and `assistant`, corresponding to the two inputs and responses.

## Boundaries

The example’s second response is scripted. It checks continuity of conversation history, not whether a real model understood that history. The in-memory storage used here also loses messages when the process restarts; retaining conversations across processes requires a persistent backend.

Do not start a second Run while the same Session already has an active one. Wait for completion or use [queued input](05-cancellation-and-suspension.md). Disconnecting a subscription does not automatically stop execution. A run can also stop, fail, or suspend, so the product must not treat every ending as a successful answer.

## Next steps

Next, read [Connect your own model](connect-model.md). With the runtime objects’ responsibilities clear, replace the example’s model stub with a real LLM module and verify requests and output.

If you want to jump directly to:

- [Scheduling work with Session and Run](03-streaming-and-sse.md) — Start work and collect its results later.
- [Glossary](glossary.md) — Look up terms for runtime objects and events.

## Code evidence

- `src/flops_agent/engine/runtime.py` (`Runtime.load_session`, `Runtime.start`): loading a Session and starting a Run.
- `src/flops_agent/engine/runner.py` (`Runner.run_step`) and `src/flops_agent/engine/execution.py` (`RunStatus`): model/tool steps and the state set.
- `src/flops_agent/entities/query.py` (`Query`) and `src/flops_agent/entities/agent.py` (`Agent`): input and agent entities.
