//! Fault injection at the adapter boundary. The real forwarder drops its stream and signals in one task.

use super::*;
use crate::session::work::WorkAgent;
use ai_agents_llm::mock::MockLLMProvider;
use tokio::time::{Instant, timeout};

// Pause between a generated Final and teardown without editing a running SDK turn.
async fn pending() -> (AiAgentsCognitiveAgent, TaskId, watch::Sender<bool>) {
    let memory: Arc<dyn Memory> = Arc::new(InMemoryStore::new(8));
    let hooks = VoiceAgentHooks::new();
    let runtime = AgentBuilder::new()
        .system_prompt("Offline settlement")
        .llm(Arc::new(MockLLMProvider::new("offline")))
        .memory(memory.clone())
        .hooks(hooks.clone() as Arc<dyn AgentHooks>)
        .build()
        .unwrap();
    let agent = AiAgentsCognitiveAgent::with_turn_memory(Arc::new(runtime), hooks, memory.clone());
    let turn = agent.turn_memory.as_ref().unwrap();
    let (gate, savepoint) = turn.admit().await.unwrap();
    memory
        .add_message(ChatMessage::user("question"))
        .await
        .unwrap();
    memory
        .add_message(ChatMessage::assistant("unplayed"))
        .await
        .unwrap();
    let id = TaskId::new();
    let (tx, finished) = watch::channel(false);
    turn.pending.lock().insert(
        id,
        PendingTurn {
            initial_state: None,
            gate,
            savepoint,
            finished,
        },
    );
    (agent, id, tx)
}

#[tokio::test(start_paused = true)]
async fn checked_settlement_blocks_missing_final_timeout_and_bad_savepoint() {
    for failure in ["missing", "timeout", "restore", "closed"] {
        let (agent, id, tx) = pending().await;
        let memory = agent.turn_memory.as_ref().unwrap();
        agent
            .managed
            .store(true, std::sync::atomic::Ordering::Release);
        if failure == "restore" {
            memory.pending.lock().get_mut(&id).unwrap().savepoint = MemorySnapshot::new(vec![
                ChatMessage::assistant(
                    r#"{"_ai_agents_native_tool_call":true,"id":"","tool":"lookup","arguments":{}}"#,
                ),
            ]);
        }
        if failure == "closed" {
            drop(tx);
        } else if failure != "timeout" {
            tx.send(true).unwrap();
        }
        let result = agent
            .settle_execution(
                id,
                match failure {
                    "missing" => Some("wrong"),
                    "restore" => None,
                    _ => Some("unplayed"),
                },
            )
            .await;
        assert_eq!(result.is_ok(), failure == "closed");
        assert_eq!(
            agent.isolated.load(std::sync::atomic::Ordering::Acquire),
            failure != "closed"
        );
        assert!(memory.pending.lock().is_empty());
        assert!(agent.settle_execution(id, None).await.is_err());
    }
}

#[tokio::test(start_paused = true)]
async fn settlement_waits_for_teardown_and_consumes_the_savepoint_once() {
    for explicit in [true, false] {
        let (agent, id, tx) = pending().await;
        let turn = agent.turn_memory.as_ref().unwrap();
        agent.resolve_turn(id, TurnResolution::Discard);
        agent.resolve_turn(
            id,
            TurnResolution::Audible {
                final_text: "unplayed".into(),
                heard: "wrong".into(),
            },
        );
        assert!(turn.pending.lock().is_empty());
        assert!(
            timeout(Duration::from_millis(50), turn.gate.lock())
                .await
                .is_err()
        );
        assert_eq!(turn.memory.len(), 2);
        if explicit {
            tx.send(true).unwrap();
        } else {
            drop(tx);
        }
        let (_gate, next) = timeout(Duration::from_secs(1), turn.admit())
            .await
            .unwrap()
            .unwrap();
        assert!(next.messages.is_empty());
    }
}

#[tokio::test(start_paused = true)]
async fn missing_resolution_and_live_silent_sender_leave_generated_memory() {
    for missing_resolution in [true, false] {
        let (agent, id, tx) = pending().await;
        let turn = agent.turn_memory.as_ref().unwrap();
        let start = Instant::now();
        let grace = if missing_resolution {
            tx.send(true).unwrap();
            RESOLUTION_GRACE
        } else {
            agent.resolve_turn(id, TurnResolution::Discard);
            TURN_FINISH_GRACE
        };
        let (_gate, next) = timeout(grace + Duration::from_secs(1), turn.admit())
            .await
            .unwrap()
            .unwrap();
        assert!(start.elapsed() >= grace);
        assert_eq!(next.messages.last().unwrap().content, "unplayed");
        assert!(turn.pending.lock().is_empty());
        drop(tx);
    }
}

#[tokio::test(start_paused = true)]
async fn failed_restore_releases_the_gate_without_rolling_back() {
    let (agent, id, tx) = pending().await;
    let turn = agent.turn_memory.as_ref().unwrap();
    // A malformed reserved marker makes the real store reject the entire snapshot.
    let invalid = MemorySnapshot::new(vec![ChatMessage::assistant(
        r#"{"_ai_agents_native_tool_call":true,"id":"","tool":"lookup","arguments":{}}"#,
    )]);
    let probe: Arc<dyn Memory> = Arc::new(InMemoryStore::new(8));
    assert!(probe.restore(invalid.clone()).await.is_err());
    turn.pending.lock().get_mut(&id).unwrap().savepoint = invalid;
    tx.send(true).unwrap();
    agent.resolve_turn(id, TurnResolution::Discard);
    let (_gate, next) = timeout(Duration::from_secs(1), turn.admit())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(next.messages.last().unwrap().content, "unplayed");
}
