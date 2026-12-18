//! Check the actual role adapter, bound execution and next model input under a withheld playback ACK.
use super::*;
use crate::agent::framework::{AiAgentsCognitiveAgent, VoiceAgentHooks};
use ai_agents::agent::AgentBuilder;
use ai_agents::hooks::AgentHooks;
use ai_agents::memory::{InMemoryStore, Memory};
use ai_agents::tools::{
    Tool, ToolExecutionContext, ToolOperationKind, ToolResult, ToolSafetyMetadata,
};
use ai_agents_llm::mock::MockLLMProvider;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
struct Lookup(AtomicUsize);
#[async_trait::async_trait]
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
        self.0.fetch_add(1, Ordering::SeqCst);
        ToolResult::ok(json!({"status":"ok","target":args["target"]}).to_string())
    }
}

fn agent(
    policy: &Arc<WorkPolicy>,
    replies: Vec<String>,
    tool: Option<Arc<Lookup>>,
) -> (Arc<AiAgentsCognitiveAgent>, MockLLMProvider) {
    let memory: Arc<dyn Memory> = Arc::new(InMemoryStore::new(40));
    let hooks = VoiceAgentHooks::with_session_policy(policy.clone());
    let mut mock = MockLLMProvider::new("offline");
    mock.set_responses(replies, false);
    let mut builder = if let Some(tool) = tool {
        AgentBuilder::from_yaml(
            r#"
name: Lookup
system_prompt: '{{ context.voice.brief }}'
tools: [lookup]
states:
  initial: query
  states:
    query:
      prompt: Look up the request.
      transitions:
        - to: reviewed
          guard: {context: {route: {eq: checked}}}
    reviewed:
      regenerate_on_enter: false
      prompt: Use the verified receipt.
"#,
        )
        .unwrap()
        .tool(hooks.bind_tool(tool))
    } else {
        AgentBuilder::new().system_prompt("{{ context.voice.brief }}")
    };
    builder = builder
        .memory(memory.clone())
        .hooks(hooks.clone() as Arc<dyn AgentHooks>)
        .llm(Arc::new(mock.clone()));
    let runtime = Arc::new(builder.build().unwrap());
    (
        Arc::new(AiAgentsCognitiveAgent::with_turn_memory(
            runtime, hooks, memory,
        )),
        mock,
    )
}

#[tokio::test(start_paused = true)]
async fn managed_roles_preserve_origin_and_advance_before_ack_grace() {
    run_session(false).await;
}

#[tokio::test(start_paused = true)]
async fn same_role_continues_from_verified_tool_fact_not_a_second_call() {
    run_session(true).await;
}

async fn run_session(ask: bool) {
    let host = Arc::new(Host::default());
    let policy = WorkPolicy::new(host.clone());
    let tool = Arc::new(Lookup::default());
    let call = json!({"tool":"lookup","arguments":{"target":"19"}}).to_string();
    let first = if ask { "Approve?" } else { RESULT };
    let result = json!({"text":first,"outcome":"found"}).to_string();
    let (work, work_model) = agent(
        &policy,
        vec![call, result, "Continued.".into()],
        Some(tool.clone()),
    );
    let runtime = work.runtime();
    let (chat, chat_model) = agent(
        &policy,
        vec!["First sentence. Hidden tail.".into(), "Next.".into()],
        None,
    );
    let config=VoiceRuntimeConfig::from_yaml_str("tools: {effects: {lookup: pure_read}}\nspeech:\n  outcomes:\n    found: {operation: lookup, class: factual, receipt_fields: {status: ok}, bindings: [target]}").unwrap();
    let sink = Arc::new(RecordedPlayback::default());
    let brain = semantic_brain(vec![]);
    let (session, _) = VoiceSessionBuilder::for_work(
        Arc::new(config),
        sink.clone(),
        Arc::new(crate::tts::fake::FakeTts::new(24000, 60, 2)),
        work,
        chat,
        policy,
    )
    .with_interaction_brain(brain.clone())
    .build();
    let mut t = Trial {
        session,
        brain,
        sink,
        scripts: Arc::new(Scripts::default()),
        zero: Instant::now(),
        lookup_targets: HashMap::new(),
    };
    t.utter(LOOKUP, decision("time", "19", false)).await;
    let mut source = None;
    let id = loop {
        match t.receive().await {
            VoiceEvent::InvocationProof { task_id, proof, .. } => {
                assert!(proof.usable());
                source = Some(task_id);
            }
            VoiceEvent::AgentFinal { task_id, .. } => break task_id,
            VoiceEvent::AgentFailed { message, .. } => panic!("{message}"),
            _ => (),
        }
    };
    assert_eq!(Some(id), source);
    let key = format!(
        "voice-turn-{}",
        t.session.state.committed_user_turns[0].turn_id
    );
    let prompt = t.delivered(id, first).await;
    if ask {
        // The route depends on the verified read, not on the model proposing a tool call.
        assert_eq!(
            t.session.metrics.counter("voice_execution_settled_total"),
            1
        );
        assert_eq!(runtime.current_state().as_deref(), Some("query"));
        runtime.set_context("route", json!("checked")).unwrap();
        let q = Question {
            id: prompt,
            work: t.session.work_version().unwrap(),
            expected: ExpectedAnswerType::YesNo,
            expires_at_us: 30_000_000,
        };
        host.actions.lock().push_back(Decision {
            action: WorkAction::Answer(q),
            speech: SpeechPreference::Unchanged,
        });
        t.utter("continue", assessment(UserSpeechState::Answer, Some(true)))
            .await;
        let next = loop {
            match t.receive().await {
                VoiceEvent::AgentFinal { task_id, .. } => break task_id,
                VoiceEvent::AgentFailed { message, .. } => panic!("{message}"),
                _ => (),
            }
        };
        t.delivered(next, "Continued.").await;
        let call = work_model.last_call().unwrap();
        let system = call
            .messages
            .iter()
            .filter(|m| matches!(m.role, ai_agents::llm::Role::System))
            .map(|m| m.content.as_str())
            .collect::<String>();
        assert!(
            system.contains(&key) && system.contains("verified") && system.contains("Approve?")
        );
        let history = call
            .messages
            .iter()
            .filter(|m| !matches!(m.role, ai_agents::llm::Role::System))
            .map(|m| m.content.as_str())
            .collect::<String>();
        assert_eq!(runtime.current_state().as_deref(), Some("reviewed"));
        assert!(system.contains(r#""target":"19""#) && system.contains(r#""status":"ok""#));
        assert_eq!(history.contains("lookup"), history.contains("status"));
        assert!(!history.contains("Approve?"));
        assert_eq!(tool.0.load(Ordering::SeqCst), 1);
        assert_eq!(work_model.call_count(), 3);
        t.session.shutdown_active_work().await;
        assert_eq!(
            t.session.metrics.counter("voice_execution_settled_total"),
            2
        );
        return;
    }
    let mut old = None;
    for (input, answer) in [(FIRST, "First sentence."), (SECOND, "Next.")] {
        host.actions.lock().push_back(Decision {
            action: WorkAction::Conversation,
            speech: SpeechPreference::Unchanged,
        });
        t.utter(input, assessment(UserSpeechState::Complete, Some(true)))
            .await;
        let VoiceEvent::AgentStarted { task_id, .. } = t.receive().await else {
            panic!()
        };
        loop {
            match t.receive().await {
                VoiceEvent::AgentFinal { .. } => break,
                VoiceEvent::AgentFailed { message, .. } => panic!("{message}"),
                _ => (),
            }
        }
        let speech = t.playing(Some(task_id), answer).await;
        if let Some(previous) = old {
            t.ack(previous).await;
            assert_eq!(t.session.state.active_speech_id, Some(speech));
            t.ack(speech).await;
        }
        old = Some(speech);
    }
    assert!(t.zero.elapsed() < Duration::from_secs(10));
    assert_eq!(tool.0.load(Ordering::SeqCst), 1);
    assert_eq!(work_model.call_count(), 2);
    let call = chat_model.last_call().unwrap();
    assert!(
        call.messages
            .iter()
            .all(|m| !m.content.contains("Hidden tail"))
    );
    let system = call
        .messages
        .iter()
        .filter(|m| matches!(m.role, ai_agents::llm::Role::System))
        .map(|m| m.content.as_str())
        .collect::<String>();
    assert!(system.contains(&key) && system.contains("verified") && system.contains(RESULT));
    t.session.shutdown_active_work().await;
    assert_eq!(
        t.session.metrics.counter("voice_execution_settled_total"),
        3
    );
}
