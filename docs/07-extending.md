# Give your agent a tool

**Reader question:** How do I let the model call my function and verify that the result reaches the next request?

**Prerequisites:** Run [the basic two-turn example](02-core-concepts.md). **Outcome:** Register a tool, execute a deterministic call, and inspect its result in history.

## Try it

Run the example for your SDK. A scripted model separates the question of whether a model chooses to call a tool from whether the tool is wired correctly.

<!-- lang-tabs -->
<details open>
<summary>Python</summary>

Save as `tool_check.py` and run `python tool_check.py`.

```python
import asyncio
from flops_agent import (
    Query, Runtime, Session, TextStreamChunk,
    ToolCallStreamChunk, ToolResult,
)

async def get_weather(city: str) -> dict:
    """Return sample weather without contacting a real weather service."""
    return {"city": city, "forecast": "sunny"}

class ScriptedToolLLM:
    def __init__(self):
        self._step = 0

    async def acompletion(self, **kwargs):
        self._step += 1
        step = self._step
        async def stream():
            if step == 1:
                yield ToolCallStreamChunk(
                    index=0, id="weather-1", name="get_weather",
                    arguments_delta='{"city": "London"}',
                )
            else:
                yield TextStreamChunk(text="The sample weather is sunny.")
        return stream()

async def main():
    runtime = Runtime(llm=ScriptedToolLLM(), tools=[get_weather])
    session = Session("tool-demo")
    run = runtime.start(session, Query.text("What is the weather in London?"))
    async for delivery in run.subscribe():
        if isinstance(delivery.event, ToolResult):
            print("Tool result:", delivery.event.result)
    print("History roles:", [m["role"] for m in session.messages])
    assert any(m["role"] == "tool" for m in session.messages)
    assert (await run.wait()).value == "done"

asyncio.run(main())
```

</details>
<details>
<summary>JavaScript / TypeScript</summary>

Save as `tool_check.mjs` and run `node tool_check.mjs`.

```js
import {
  Query, Runtime, Session, TextStreamChunk,
  ToolCallStreamChunk, ToolResult,
} from "flops_agent_js";

async function get_weather({ city }) {
  return { city, forecast: "sunny" };
}

let step = 0;
const llm = {
  async acompletion() {
    step += 1;
    async function* stream() {
      if (step === 1) {
        yield new ToolCallStreamChunk({
          index: 0, id: "weather-1", name: "get_weather",
          arguments_delta: '{"city": "London"}',
        });
      } else {
        yield new TextStreamChunk({ text: "The sample weather is sunny." });
      }
    }
    return stream();
  },
};

const runtime = new Runtime({ llm, tools: [get_weather] });
const session = new Session("tool-demo");
const run = runtime.start(session, Query.text("What is the weather in London?"));
for await (const delivery of run.subscribe()) {
  if (delivery.event instanceof ToolResult) {
    console.log("Tool result:", delivery.event.result);
  }
}
console.log("History roles:", session.messages.map((m) => m.role));
```

</details>
<details>
<summary>Rust</summary>

```rust
use std::sync::{atomic::{AtomicUsize, Ordering}, Arc};
use async_trait::async_trait;
use futures::{stream, StreamExt};
use serde_json::{json, Map, Value};
use flops_agent_rust::{
    AgentEvent, ChunkStream, InMemoryDatabase, LLMStreamClient, LlmError,
    Query, Runtime, StreamChunk, TextStreamChunk, ToolCallStreamChunk,
    ToolContext, ToolOutcome, ToolRegistry,
};

struct ScriptedToolLLM(AtomicUsize);

#[async_trait]
impl LLMStreamClient for ScriptedToolLLM {
    async fn acompletion(&self, _req: Map<String, Value>) -> Result<ChunkStream, LlmError> {
        let step = self.0.fetch_add(1, Ordering::SeqCst);
        let chunk = if step == 0 {
            StreamChunk::ToolCall(ToolCallStreamChunk {
                index: 0, id: Some("weather-1".into()), name: Some("get_weather".into()),
                arguments_delta: Some("{\"city\": \"London\"}".into()),
            })
        } else {
            StreamChunk::Text(TextStreamChunk { text: "The sample weather is sunny.".into() })
        };
        Ok(Box::pin(stream::iter(vec![Ok(chunk)])))
    }
}

#[tokio::main]
async fn main() {
    let registry = Arc::new(ToolRegistry::new());
    registry.register_tool(
        "/tools",
        "get_weather",
        json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Return sample weather.",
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
                ToolOutcome::ok(json!({"city": city, "forecast": "sunny"}))
            })
        })),
        None, None, None,
    );
    let runtime = Runtime::builder()
        .llm(Arc::new(ScriptedToolLLM(AtomicUsize::new(0))))
        .registry(registry)
        .database(Arc::new(InMemoryDatabase::new()))
        .build();
    let session = runtime.load_session("tool-demo", "", None, true).await.unwrap().unwrap();
    let run = runtime.start(session, Some(Query::text("What is the weather in London?")), None, None, None).unwrap();
    let mut sub = run.subscribe(0).await;
    while let Some(delivery) = sub.next().await {
        if let AgentEvent::ToolResult(ev) = delivery.event {
            println!("Tool result: {}", ev.result);
        }
    }
    let saved = runtime.load_session("tool-demo", "", None, true).await.unwrap().unwrap();
    let roles: Vec<_> = saved.messages.iter().filter_map(|m| m.get("role")).collect();
    println!("History roles: {:?}", roles);
}
```

</details>
<!-- /lang-tabs -->

## Check the result

You should see a result containing city and forecast, and history roles `user -> assistant -> tool -> assistant`. This verifies registration, dispatch, and history writeback. The scripted final sentence does not prove that a model understands arbitrary tool results. After switching to a real model, separately verify that it can choose the tool and use its result.

## Define the argument boundary

In Python and JavaScript / TypeScript, ordinary function schemas are derived from the signature, but the current minimal implementation declares parameters as strings. **It does not fully infer type annotations.** For numbers, enums, nested objects, or stricter constraints, pass `{"schema": schema, "fn": handler}` with an explicit OpenAI-style tool description. In Rust, tools always register an explicit JSON schema on `ToolRegistry`.

A schema alone does not implement a tool. You also need a handler or executor route. Validate model-generated arguments inside your business handler; a schema does not replace user permissions or business authorization.

## When to extend further

If all you need is one function, stop here. For tool gates, identity and memory, or remote execution, read [Put product policy at the right extension point](customize-runner.md). The Runner, Memory, and Executor material formerly on this page is expanded there. Projection and summarization are consolidated in [Control model input](context-window.md).

ToolRegistry can manage tool packages, visibility, and execution routes. Introduce packages and capability filtering only after identifying a need that a flat tool list cannot meet. See the [API contract](api_surface.md).

## Next steps

Next, read [Implement product policy at the right extension point](customize-runner.md) to add a refusal condition to the tool you just connected. Verify that a denial returns to the model without executing the tool.

## Code evidence

- `src/flops_agent/tools/schema.py` (`normalize_tools`, `schema_from_callable`): accepted tool forms and string-parameter inference.
- `src/flops_agent/engine/runtime.py` (`Runtime.__init__`): flat tools are registered in the default package.
- `src/flops_agent/engine/runner.py` (`Runner._handle_tool_call`): tool execution, interaction, and result writeback.
