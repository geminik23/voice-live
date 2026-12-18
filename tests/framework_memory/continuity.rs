//! Real SDK streams with offline providers. A withheld resolution models a pending playback report, not a device ACK.

use super::*;
use ai_agents::llm::{LLMChunk, LLMConfig, LLMError, LLMFeature, LLMProvider, LLMResponse};
use ai_agents::tools::{
    Tool, ToolExecutionContext, ToolOperationKind, ToolResult, ToolSafetyMetadata,
};
use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;
use voice_live::VoiceEvent;
use voice_live::session::task_runner::run_task_turn_with_timeout;
use voice_live::session::work::WorkAgent;

const LIMIT: Duration = Duration::from_secs(1);

// Block the first provider call itself, not a downstream reader of already generated events.
struct BlockFirst {
    mock: MockLLMProvider,
    entered: Notify,
    release: Notify,
    first: std::sync::atomic::AtomicBool,
}

impl BlockFirst {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            mock: mock_with(&["result", "next"]),
            entered: Notify::new(),
            release: Notify::new(),
            first: true.into(),
        })
    }

    async fn wait(&self) {
        if self.first.swap(false, std::sync::atomic::Ordering::SeqCst) {
            self.entered.notify_one();
            self.release.notified().await;
        }
    }

    fn agent(self: &Arc<Self>) -> Arc<dyn CognitiveAgent> {
        let memory: Arc<dyn Memory> = Arc::new(InMemoryStore::new(40));
        let hooks = VoiceAgentHooks::new();
        let runtime = AgentBuilder::new()
            .system_prompt("Offline lookup")
            .llm(self.clone())
            .memory(memory.clone())
            .hooks(hooks.clone() as Arc<dyn AgentHooks>)
            .build()
            .unwrap();
        Arc::new(AiAgentsCognitiveAgent::with_turn_memory(
            Arc::new(runtime),
            hooks,
            memory,
        ))
    }
}

#[async_trait]
impl LLMProvider for BlockFirst {
    async fn complete(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> Result<LLMResponse, LLMError> {
        self.wait().await;
        self.mock.complete(messages, config).await
    }
    async fn complete_stream(
        &self,
        messages: &[ChatMessage],
        config: Option<&LLMConfig>,
    ) -> Result<Box<dyn futures::Stream<Item = Result<LLMChunk, LLMError>> + Unpin + Send>, LLMError>
    {
        self.wait().await;
        self.mock.complete_stream(messages, config).await
    }
    fn provider_name(&self) -> &str {
        "mock"
    }
    fn supports(&self, feature: LLMFeature) -> bool {
        self.mock.supports(feature)
    }
}

fn settle(agent: &Arc<dyn CognitiveAgent>, id: TaskId, text: &str, heard: &str) {
    agent.resolve_turn(
        id,
        TurnResolution::Audible {
            final_text: text.into(),
            heard: heard.into(),
        },
    );
}

async fn reply(agent: &Arc<dyn CognitiveAgent>, id: TaskId, input: &str, brief: &str) -> String {
    timeout(LIMIT, run_turn(agent, request(id, input, brief)))
        .await
        .expect("must not depend on the ten-second grace")
}

#[tokio::test(start_paused = true)]
async fn two_consecutive_answers_finish_inside_one_blocked_lookup() {
    let provider = BlockFirst::new();
    let task = provider.agent();
    let lookup = TaskId::new();
    let worker = task.clone();
    let running =
        tokio::spawn(
            async move { run_turn(&worker, request(lookup, "lookup", "only task")).await },
        );
    timeout(LIMIT, provider.entered.notified()).await.unwrap();
    let mock = mock_with(&["four people", "Gangnam"]);
    let (chat, memory) = build_agent(&mock);
    for (question, answer) in [("How many?", "four people"), ("Where?", "Gangnam")] {
        let id = TaskId::new();
        assert_eq!(
            reply(&chat, id, question, "confirmed: four, Gangnam").await,
            answer
        );
        settle(&chat, id, answer, answer);
        assert!(!running.is_finished());
    }
    let second = mock.last_call().unwrap();
    assert_eq!(
        contents(&second.messages, Role::User),
        ["How many?", "Where?"]
    );
    assert_eq!(contents(&second.messages, Role::Assistant), ["four people"]);
    assert_eq!(
        contents(&memory.get_messages(None).await.unwrap(), Role::Assistant),
        ["four people", "Gangnam"]
    );
    provider.release.notify_one();
    assert_eq!(timeout(LIMIT, running).await.unwrap().unwrap(), "result");
    assert_eq!(provider.mock.call_count(), 1);
    assert_eq!(
        contents(&provider.mock.last_call().unwrap().messages, Role::User),
        ["lookup"]
    );
    task.resolve_turn(lookup, TurnResolution::Discard);
}

#[tokio::test(start_paused = true)]
async fn sdk_root_serializes_even_without_an_adapter_memory_gate() {
    let mock = mock_with(&["next"]);
    let runtime = AgentBuilder::new()
        .system_prompt("Offline")
        .llm(Arc::new(mock.clone()))
        .build()
        .unwrap();
    let first = runtime.chat_stream_events("first").await.unwrap();
    let second = runtime.chat_stream_events("second");
    tokio::pin!(second);
    assert!(timeout(LIMIT, &mut second).await.is_err());
    assert_eq!(mock.call_count(), 0);
    drop(first);
    let stream = timeout(LIMIT, second).await.unwrap().unwrap();
    drop(stream);
}

#[tokio::test(start_paused = true)]
async fn withheld_resolution_blocks_only_its_own_role() {
    for (waiting, independent) in [("task result", "side question"), ("first answer", "lookup")] {
        let mock = mock_with(&["unplayed", "later"]);
        let (owner, _) = build_agent(&mock);
        let (other, _) = build_agent(&mock_with(&["ready"]));
        let id = TaskId::new();
        let result = reply(&owner, id, waiting, "pending").await;
        let next = TaskId::new();
        let next_call = run_turn(&owner, request(next, "follow up", "pending"));
        tokio::pin!(next_call);
        assert!(timeout(LIMIT, &mut next_call).await.is_err());
        let other_id = TaskId::new();
        assert_eq!(
            reply(&other, other_id, independent, "separate").await,
            "ready"
        );
        other.resolve_turn(other_id, TurnResolution::Discard);
        assert_eq!(mock.call_count(), 1);
        settle(&owner, id, &result, "[voice-live:undelivered]");
        assert_eq!(timeout(LIMIT, next_call).await.unwrap(), "later");
        assert_eq!(
            contents(&mock.last_call().unwrap().messages, Role::Assistant),
            ["[voice-live:undelivered]"]
        );
        owner.resolve_turn(next, TurnResolution::Discard);
    }
}

#[tokio::test(start_paused = true)]
async fn runner_cancellation_and_timeout_drop_the_stream_before_reuse() {
    for mode in ["before", "during", "timeout"] {
        let provider = BlockFirst::new();
        let agent = provider.agent();
        let id = TaskId::new();
        let cancel = CancellationToken::new();
        let (tx, mut rx) = mpsc::channel(8);
        if mode == "before" {
            cancel.cancel();
        }
        let worker = tokio::spawn(run_task_turn_with_timeout(
            agent.clone(),
            request(id, "abandoned", "old"),
            cancel.clone(),
            tx,
            Arc::new(voice_live::meta::ClockMetaFactory::new(
                voice_live::clock::default_clock(),
            )),
            Duration::from_secs(2),
        ));
        if mode != "before" {
            timeout(LIMIT, provider.entered.notified()).await.unwrap();
            assert!(
                matches!(rx.recv().await, Some(VoiceEvent::AgentStarted { task_id, .. }) if task_id == id)
            );
            if mode == "during" {
                cancel.cancel();
            }
        }
        timeout(Duration::from_secs(3), worker)
            .await
            .unwrap()
            .unwrap();
        if mode == "timeout" {
            let Some(VoiceEvent::AgentFailed {
                task_id, message, ..
            }) = rx.recv().await
            else {
                panic!("missing timeout event");
            };
            assert_eq!(task_id, id);
            assert!(message.contains("timed out"));
        }
        assert!(rx.recv().await.is_none());
        if mode == "before" {
            assert!(provider.first.load(std::sync::atomic::Ordering::SeqCst));
            provider.release.notify_one();
        } else {
            agent.resolve_turn(id, TurnResolution::Discard);
        }
        let next = TaskId::new();
        assert_eq!(reply(&agent, next, "fresh", "new").await, "result");
        assert_eq!(
            contents(&provider.mock.last_call().unwrap().messages, Role::User),
            ["fresh"]
        );
        agent.resolve_turn(next, TurnResolution::Discard);
    }
}

#[tokio::test(start_paused = true)]
async fn provider_error_does_not_pin_the_next_request_after_discard() {
    let mut mock = mock_with(&["recovered"]);
    mock.set_error("offline error");
    let (agent, _) = build_agent(&mock);
    let id = TaskId::new();
    let mut stream = agent
        .start_turn(request(id, "failed", "old"))
        .await
        .unwrap();
    assert!(matches!(
        timeout(LIMIT, stream.next_event()).await.unwrap().unwrap(),
        Some(CognitiveEvent::Failed { .. })
    ));
    drop(stream);
    agent.resolve_turn(id, TurnResolution::Discard);
    mock.clear_error();
    let next = TaskId::new();
    assert_eq!(reply(&agent, next, "fresh", "new").await, "recovered");
    assert_eq!(
        contents(&mock.last_call().unwrap().messages, Role::User),
        ["fresh"]
    );
    agent.resolve_turn(next, TurnResolution::Discard);
}

#[tokio::test(start_paused = true)]
async fn actual_regeneration_keeps_the_draft_but_reconciles_the_final() {
    for heard in [
        Some("[voice-live:undelivered]"),
        Some("first… [voice-live:interrupted]"),
        None,
    ] {
        let mock = mock_with(&["stale draft", "first and second", "next"]);
        let memory: Arc<dyn Memory> = Arc::new(InMemoryStore::new(40));
        let hooks = VoiceAgentHooks::new();
        let runtime = Arc::new(
            AgentBuilder::from_yaml(
                r#"
name: OfflineRouting
system_prompt: Route the request.
streaming: {enabled: true}
states:
  initial: intake
  states:
    intake:
      prompt: Intake
      transitions:
        - to: ready
          guard: {context: {route: {eq: ready}}}
    ready:
      prompt: Ready
"#,
            )
            .unwrap()
            .llm(Arc::new(mock.clone()))
            .memory(memory.clone())
            .hooks(hooks.clone() as Arc<dyn AgentHooks>)
            .build()
            .unwrap(),
        );
        runtime.set_context("route", json!("ready")).unwrap();
        let agent: Arc<dyn CognitiveAgent> = Arc::new(AiAgentsCognitiveAgent::with_turn_memory(
            runtime.clone(),
            hooks,
            memory.clone(),
        ));
        let id = TaskId::new();
        let result = reply(&agent, id, "route", "first").await;
        assert_eq!(runtime.current_state().as_deref(), Some("ready"));
        assert_eq!(result, "first and second");
        assert_eq!(
            contents(&memory.get_messages(None).await.unwrap(), Role::Assistant),
            ["stale draft", "first and second"]
        );
        if let Some(heard) = heard {
            settle(&agent, id, &result, heard);
        } else {
            agent.resolve_turn(id, TurnResolution::Discard);
        }
        let next = TaskId::new();
        assert_eq!(reply(&agent, next, "continue", "next").await, "next");
        let messages = mock.last_call().unwrap().messages;
        let assistants = contents(&messages, Role::Assistant);
        if let Some(heard) = heard {
            assert_eq!(assistants, ["stale draft", heard]);
        } else {
            // Restoring messages does not restore the state machine.
            assert!(assistants.is_empty());
            assert_eq!(contents(&messages, Role::User), ["continue"]);
            assert_eq!(runtime.current_state().as_deref(), Some("ready"));
            assert_eq!(mock.call_count(), 3);
        }
        agent.resolve_turn(next, TurnResolution::Discard);
    }
}

#[tokio::test(start_paused = true)]
async fn missing_final_leaks_the_original_on_reuse_but_not_in_a_fresh_runtime() {
    let mock = mock_with(&["unheard", "next"]);
    let (agent, _) = build_agent(&mock);
    let id = TaskId::new();
    assert_eq!(reply(&agent, id, "first", "old").await, "unheard");
    settle(&agent, id, "wrong final", "[voice-live:undelivered]");
    let next = TaskId::new();
    reply(&agent, next, "again", "new").await;
    assert_eq!(
        contents(&mock.last_call().unwrap().messages, Role::Assistant),
        ["unheard"]
    );
    agent.resolve_turn(next, TurnResolution::Discard);
    let clean = mock_with(&["ok"]);
    let (fresh, _) = build_agent(&clean);
    let id = TaskId::new();
    reply(
        &fresh,
        id,
        "again",
        "verified: first request pending delivery",
    )
    .await;
    assert!(contents(&clean.last_call().unwrap().messages, Role::Assistant).is_empty());
    fresh.resolve_turn(id, TurnResolution::Discard);
}

#[tokio::test(start_paused = true)]
async fn checked_transition_keeps_the_workflow_and_excludes_unheard_text() {
    let mock = mock_with(&["stale draft", "undelivered final", "next"]);
    let memory: Arc<dyn Memory> = Arc::new(InMemoryStore::new(40));
    let hooks = VoiceAgentHooks::new();
    let runtime = Arc::new(
        AgentBuilder::from_yaml(
            r#"
name: CheckedRouting
system_prompt: 'Environment: {{ context.voice.brief }}'
streaming: {enabled: true}
states:
  initial: intake
  states:
    intake:
      prompt: Intake
      transitions:
        - to: ready
          guard: {context: {route: {eq: ready}}}
    ready:
      prompt: Ready
"#,
        )
        .unwrap()
        .llm(Arc::new(mock.clone()))
        .memory(memory.clone())
        .hooks(hooks.clone() as Arc<dyn AgentHooks>)
        .build()
        .unwrap(),
    );
    runtime.set_context("route", json!("ready")).unwrap();
    let checked = Arc::new(AiAgentsCognitiveAgent::with_turn_memory(
        runtime.clone(),
        hooks,
        memory,
    ));
    let agent: Arc<dyn CognitiveAgent> = checked.clone();
    let first = TaskId::new();
    let text = reply(&agent, first, "route", "request").await;
    assert_eq!(text, "undelivered final");
    checked.settle_execution(first, Some(&text)).await.unwrap();
    let next = TaskId::new();
    assert_eq!(
        reply(&agent, next, "continue", "confirmed prefix only").await,
        "next"
    );
    assert_eq!(runtime.current_state().as_deref(), Some("ready"));
    let call = mock.last_call().unwrap();
    assert!(call.messages.iter().all(|m|!m.content.contains("stale draft") && !m.content.contains("undelivered final")));
    assert!(
        contents(&call.messages, Role::System)
            .join(" ")
            .contains("confirmed prefix only")
    );
    checked.settle_execution(next, Some("next")).await.unwrap();
}

struct Lookup(tokio::sync::Barrier);
#[async_trait]
impl Tool for Lookup {
    fn id(&self) -> &str {
        "lookup"
    }
    fn name(&self) -> &str {
        "Lookup"
    }
    fn description(&self) -> &str {
        "Offline read"
    }
    fn input_schema(&self) -> Value {
        json!({"type":"object","properties":{"target":{"type":"string"}},"required":["target"]})
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::read_only(ToolOperationKind::Read)
    }
    async fn execute(&self, args: Value, _: ToolExecutionContext) -> ToolResult {
        self.0.wait().await;
        ToolResult::ok(json!({"receipt":args["target"]}).to_string())
    }
}

async fn lookup_session(tool: Arc<Lookup>, target: &str, other: &str) {
    let call = json!({"tool":"lookup","arguments":{"target":target}}).to_string();
    let mock = mock_with(&[&call, "unplayed result", "continued"]);
    let hooks = VoiceAgentHooks::new();
    let memory: Arc<dyn Memory> = Arc::new(InMemoryStore::new(40));
    let runtime = AgentBuilder::from_yaml(
        "name: Lookup\nsystem_prompt: '{{ context.voice.brief }}'\ntools: [lookup]",
    )
    .unwrap()
    .llm(Arc::new(mock.clone()))
    .memory(memory.clone())
    .hooks(hooks.clone() as Arc<dyn AgentHooks>)
    .tool(hooks.bind_tool(tool))
    .build()
    .unwrap();
    let agent: Arc<dyn CognitiveAgent> = Arc::new(AiAgentsCognitiveAgent::with_turn_memory(
        Arc::new(runtime),
        hooks,
        memory.clone(),
    ));
    let id = TaskId::new();
    let input = format!("find {target}");
    let req = request(id, &input, "first");
    let key = req.context.idempotency_key.clone();
    let mut stream = agent.start_turn(req).await.unwrap();
    let mut receipts = vec![];
    loop {
        match timeout(LIMIT, stream.next_event())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
        {
            CognitiveEvent::InvocationProof { task_id, proof, .. } => {
                assert_eq!(task_id, id);
                assert!(proof.usable());
                assert_eq!(proof.arguments["target"], target);
                receipts
                    .push(serde_json::from_str::<Value>(&proof.output).unwrap()["receipt"].clone());
            }
            CognitiveEvent::Final { text } => {
                assert_eq!(text, "unplayed result");
                break;
            }
            CognitiveEvent::Failed { message } => panic!("{message}"),
            _ => {}
        }
    }
    drop(stream);
    assert_eq!(receipts, [json!(target)]);
    let before = memory.get_messages(None).await.unwrap();
    assert!(
        before.iter().any(|m| m.content.contains("lookup")),
        "{before:?}"
    );
    assert!(
        before.iter().any(|m| m.content.contains("receipt")),
        "{before:?}"
    );
    agent.resolve_turn(id, TurnResolution::Discard);
    // Only the verified value and delivery status cross this boundary, never the raw generated reply.
    let brief = format!(
        "confirmed request: {input}; receipt: {}; pending delivery; source: {key}",
        receipts[0]
    );
    let next = TaskId::new();
    assert_eq!(reply(&agent, next, "status?", &brief).await, "continued");
    let messages = mock.last_call().unwrap().messages;
    assert_eq!(contents(&messages, Role::User), ["status?"]);
    assert!(contents(&messages, Role::Assistant).is_empty());
    assert!(contents(&messages, Role::System).join(" ").contains(&brief));
    let after = memory.get_messages(None).await.unwrap();
    assert!(after.iter().all(|m| !m.content.contains("lookup")
        && !m.content.contains("receipt")
        && !m.content.contains(&key)));
    assert!(
        mock.call_history()
            .iter()
            .all(|call| call.messages.iter().all(|m| !m.content.contains(other)))
    );
    assert!(
        messages
            .iter()
            .all(|m| !m.content.contains(other) && !m.content.contains("unplayed result"))
    );
    assert_eq!(mock.call_count(), 3);
    assert_eq!(
        contents(&memory.get_messages(None).await.unwrap(), Role::User),
        ["status?"]
    );
    agent.resolve_turn(next, TurnResolution::Discard);
}

#[tokio::test(start_paused = true)]
async fn independent_sessions_rebuild_from_their_own_receipts_not_generated_replies() {
    let tool = Arc::new(Lookup(tokio::sync::Barrier::new(2)));
    tokio::join!(
        lookup_session(tool.clone(), "order-blue", "order-red"),
        lookup_session(tool, "order-red", "order-blue")
    );
}
