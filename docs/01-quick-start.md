# Build your first app

By the end of this tutorial, you will have a minimal agent app: it calls a tool you define, then replies using the tool result. You do not need an API key or a repository clone.

## Set up your environment

Choose your SDK language below and set up a project directory. Python installs `flops-agent` (v0.4.0) from PyPI, JavaScript / TypeScript installs `flops_agent_js` (v0.3.0) from npm, and Rust references `flops_agent_rust` (v0.3.0) from local source until it is published on crates.io:

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

Requires Python 3.10 or later. In a Unix-like terminal, create a directory and virtual environment, then install from PyPI:

```sh
mkdir my-first-agent
cd my-first-agent
python3 -m venv .venv
. .venv/bin/activate
pip install "flops-agent[providers]==0.4.0"
```

The `providers` extra includes the HTTP client dependency for connecting a real model later.

</details>
<details>
<summary>JavaScript / TypeScript</summary>

Requires Node.js 20 or later. Create an ESM project and install `flops_agent_js` from npm:

```sh
mkdir my-first-agent
cd my-first-agent
npm init -y
npm pkg set type=module
npm install flops_agent_js@0.3.0
```

`flops_agent_js` has zero runtime dependencies and uses Node's built-in `fetch` for real model calls later.

</details>
<details>
<summary>Rust</summary>

`flops_agent_rust` (v0.3.0) is not yet published on crates.io. Create a binary crate and reference a local checkout of `flops_agent_rust` in `Cargo.toml`:

```toml
[package]
name = "my-first-agent"
version = "0.1.0"
edition = "2021"

[dependencies]
flops_agent_rust = { path = "../flops_agent_rust" }
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
futures = "0.3"
async-trait = "0.1"
serde_json = "1"
```

</details>
<!-- /lang-tabs -->

## Write your app

Runtime brings together the app’s LLM module, tools, storage, and executor. This tutorial uses the package’s in-memory storage and local executor, plus the scripted stand-in below, to get the flow running. Once you see a reply, replace the components one at a time as needed.

You will encounter four of these parts here:

- `llm` → `PseudoLLMStreamClient` (a scripted stand-in; for a real model, see [Connect your own model](connect-model.md))
- `tools` → `get_weather` (your business tool; for more, see [Give your agent a tool](07-extending.md))
- `database / run_store` → in-memory implementations (for persistence, see [Save a conversation and continue it](04-sessions-and-persistence.md))
- `memory` → not connected (optional; see [Connect long-term memory](long-term-memory.md))

Create your entry file (`app.py`, `app.mjs`, or `src/main.rs`) and add the following three blocks in order. The first defines a business tool and a model stand-in; the stand-in requests the tool, then uses its result to compose a reply.

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

```python
import asyncio
from flops_agent import (
    Agent, InMemoryDatabase, InMemoryRunStore, Query, Runner, Runtime,
    TextDelta, TextStreamChunk, ToolCallStreamChunk, ToolResult,
)
from flops_agent.seams.executor import DefaultToolExecutor


def get_weather(city: str) -> str:
    """Look up the weather for a city."""
    return f"{city}: sunny"


class PseudoLLMStreamClient:
    async def acompletion(self, **kwargs):
        async def stream():
            last = kwargs["messages"][-1]
            if last["role"] == "tool":
                yield TextStreamChunk(text=f"Result: {last['content']}")
            else:
                yield ToolCallStreamChunk(
                    index=0, id="weather-1", name="get_weather",
                    arguments_delta='{"city": "Asgard"}',
                )
        return stream()
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

```js
import {
  Agent, DefaultToolExecutor, InMemoryDatabase, InMemoryRunStore,
  Query, Runner, Runtime, TextDelta, TextStreamChunk,
  ToolCallStreamChunk, ToolResult,
} from "flops_agent_js";

function get_weather({ city }) {
  // Look up the weather for a city.
  return `${city}: sunny`;
}

class PseudoLLMStreamClient {
  async acompletion(kwargs) {
    const messages = kwargs.messages;
    async function* stream() {
      const last = messages[messages.length - 1];
      if (last.role === "tool") {
        yield new TextStreamChunk({ text: `Result: ${last.content}` });
      } else {
        yield new ToolCallStreamChunk({
          index: 0, id: "weather-1", name: "get_weather",
          arguments_delta: '{"city": "Asgard"}',
        });
      }
    }
    return stream();
  }
}
```

</details>
<details>
<summary>Rust</summary>

Rust registers explicit JSON schemas on `ToolRegistry` instead of reflecting function signatures at runtime.

```rust
use std::sync::Arc;
use async_trait::async_trait;
use futures::{stream, StreamExt};
use serde_json::{json, Map, Value};
use flops_agent_rust::{
    Agent, AgentEvent, ChunkStream, DefaultToolExecutor, InMemoryDatabase,
    InMemoryRunStore, LLMStreamClient, LlmError, Query, Runtime, StreamChunk,
    TextStreamChunk, ToolCallStreamChunk, ToolContext, ToolOutcome, ToolRegistry,
};

struct PseudoLLMStreamClient;

#[async_trait]
impl LLMStreamClient for PseudoLLMStreamClient {
    async fn acompletion(&self, request: Map<String, Value>) -> Result<ChunkStream, LlmError> {
        let last = request
            .get("messages")
            .and_then(Value::as_array)
            .and_then(|arr| arr.last())
            .cloned()
            .unwrap_or_default();
        let chunk = if last.get("role").and_then(Value::as_str) == Some("tool") {
            let content = last.get("content").and_then(Value::as_str).unwrap_or("");
            StreamChunk::Text(TextStreamChunk {
                text: format!("Result: {content}"),
            })
        } else {
            StreamChunk::ToolCall(ToolCallStreamChunk {
                index: 0,
                id: Some("weather-1".into()),
                name: Some("get_weather".into()),
                arguments_delta: Some("{\"city\": \"Asgard\"}".into()),
            })
        };
        Ok(Box::pin(stream::iter(vec![Ok(chunk)])))
    }
}
```

</details>
<!-- /lang-tabs -->

The second block assembles Runtime. `tools` (or `ToolRegistry` in Rust) registers the function and its parameter descriptions; `executor` decides how to execute it.

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

```python
def build_runtime():
    return Runtime(
        agent=Agent(),
        llm=PseudoLLMStreamClient(), tools=[get_weather],
        database=InMemoryDatabase(), run_store=InMemoryRunStore(),
        executor=DefaultToolExecutor(), runner=Runner, model="scripted-model",
    )
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

```js
function build_runtime() {
  return new Runtime({
    agent: new Agent(),
    llm: new PseudoLLMStreamClient(), tools: [get_weather],
    database: new InMemoryDatabase(), run_store: new InMemoryRunStore(),
    executor: new DefaultToolExecutor(), runner: Runner, model: "scripted-model",
  });
}
```

</details>
<details>
<summary>Rust</summary>

```rust
fn build_runtime() -> Arc<Runtime> {
    let registry = Arc::new(ToolRegistry::new());
    registry.register_tool(
        "/tools",
        "get_weather",
        json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Look up the weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }
            }
        }),
        Some(Arc::new(|args: Map<String, Value>, _ctx: ToolContext| {
            Box::pin(async move {
                let city = args.get("city").and_then(Value::as_str).unwrap_or("");
                ToolOutcome::ok(json!(format!("{city}: sunny")))
            })
        })),
        None, None, None,
    );
    Runtime::builder()
        .agent(Agent::default())
        .llm(Arc::new(PseudoLLMStreamClient))
        .registry(registry)
        .database(Arc::new(InMemoryDatabase::new()))
        .run_store(Arc::new(InMemoryRunStore::new()))
        .executor(Arc::new(DefaultToolExecutor::new(None)))
        .model("scripted-model")
        .build()
}
```

</details>
<!-- /lang-tabs -->

The app components are now declared, but no request has started. In a product, assemble and reuse Runtime at process startup; the request entry point loads a Session, submits a Query, and reads the Run's events.

## Try it

Append the third block to the same file: this demonstration entry point creates a session, starts a run, and consumes its events.

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

```python
async def main():
    runtime = build_runtime()
    session = await runtime.load_session("my-first-app")
    run = runtime.start(session, Query.text("Please check the weather in Asgard"))
    async for delivery in run:
        event = delivery.event
        if isinstance(event, ToolResult):
            print("Tool result: ", event.result, sep="")
        elif isinstance(event, TextDelta):
            print("Model reply: ", event.text, sep="")


asyncio.run(main())
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

```js
async function main() {
  const runtime = build_runtime();
  const session = await runtime.load_session("my-first-app");
  const run = runtime.start(session, Query.text("Please check the weather in Asgard"));
  for await (const delivery of run) {
    const event = delivery.event;
    if (event instanceof ToolResult) {
      console.log(`Tool result: ${event.result}`);
    } else if (event instanceof TextDelta) {
      console.log(`Model reply: ${event.text}`);
    }
  }
}

await main();
```

</details>
<details>
<summary>Rust</summary>

```rust
#[tokio::main]
async fn main() {
    let runtime = build_runtime();
    let session = runtime
        .load_session("my-first-app", "", None, true)
        .await.unwrap().unwrap();
    let run = runtime
        .start(session, Some(Query::text("Please check the weather in Asgard")), None, None, None)
        .unwrap();
    let mut sub = run.subscribe(0).await;
    while let Some(delivery) = sub.next().await {
        match delivery.event {
            AgentEvent::ToolResult(ev) => println!("Tool result: {}", ev.result.as_str().unwrap_or("")),
            AgentEvent::TextDelta(ev) => println!("Model reply: {}", ev.text),
            _ => {}
        }
    }
}
```

</details>
<!-- /lang-tabs -->

Save the file and run it in the same terminal:

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

```sh
python app.py
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

```sh
node app.mjs
```

</details>
<details>
<summary>Rust</summary>

```sh
cargo run
```

</details>
<!-- /lang-tabs -->

You will see this complete output across all three runtimes:

```text
Tool result: Asgard: sunny
Model reply: Result: Asgard: sunny
```

`load_session()` loads or creates a Session, `Query.text()` carries the user request, and `start()` returns a Run for this execution. Runner calls the model stand-in, receives a tool request, and asks the executor to call `get_weather()`; the first line is the tool's return value.

Runner writes the tool result back to the session, then calls `llm` again to generate the reply on the second line. The entry point consumes this run's events asynchronously, handling tool results and text deltas. `database` saves the session, and `run_store` saves run logs and state; these seams do not print separate lines.

## Next steps

Next, read [How a user question is answered](02-core-concepts.md). Follow the example you just ran to understand how Runtime, Session, Query, and Run relate before integrating a service.

If you want to jump directly to:

- [Connect your own model](connect-model.md) — Replace `llm` and `model`.
- [Save and continue conversations](04-sessions-and-persistence.md) — Connect persistent storage.
- [Add tools to an agent](07-extending.md) — Connect your own business tools.

## Boundaries

The scripted stand-in always queries the fictional city of Asgard, does not interpret user input, and makes no real model request; the weather function always returns "sunny" for the supplied city, does not connect to a real weather service, and includes no temperature or units. Sessions and run records exist only in the current process; use persistent implementations according to your retention needs in production. Storage backends do not retain process-local Run handles, so do not rebuild Runtime for each streaming connection.

## Code references

These paths are relative to the authoritative Python `flops-agent` v0.4.0 package (with matching module layouts in `flops_agent_js/src/flops_agent/` and `flops_agent_rust/src/`):

- `flops_agent/engine/runtime.py`: Runtime assembly, Session loading, and Run startup.
- `flops_agent/engine/runner.py`: the model and tool loop and result feedback.
- `flops_agent/seams/executor.py`, `flops_agent/tools/schema.py`: local execution and function tool registration.
- `flops_agent/seams/database.py`, `flops_agent/seams/run_store.py`: session and run storage interfaces and in-memory implementations.
- `flops_agent/entities/agent.py`, `flops_agent/entities/contracts.py`: Agent configuration and model stream chunks.
