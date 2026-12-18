use super::*;
use ai_agents::agent::AgentBuilder;
use ai_agents::hooks::AgentHooks;
use ai_agents::memory::{InMemoryStore, Memory};
use ai_agents_llm::mock::MockLLMProvider;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::{sleep, timeout};
use voice_live::agent::framework::{AiAgentsCognitiveAgent, VoiceAgentHooks};
use voice_live::agent::{AgentTurnRequest, TurnContext};
use voice_live::clock::{ClockRef, ManualClock};
use voice_live::events::AsrSource;
use voice_live::playback::{ClientPlaybackSink, PlaybackCommand};
use voice_live::semantics::SemanticFrame;
use voice_live::speech::policy::{ReplyEvidence, SessionPolicy};
use voice_live::speech::render::{ConfiguredRenderer, InvocationProof};
use voice_live::{TaskId, VoiceEvent, VoiceRuntimeConfig, VoiceSessionBuilder};

fn config() -> VoiceRuntimeConfig {
    VoiceRuntimeConfig::from_yaml_str(include_str!("../configs/ko/voice-runtime.yaml")).unwrap()
}

fn booking() -> Value {
    json!({"restaurant_id":"gangnam-table","date":"2026-12-20","time":"19:00","party_size":4,"customer_name":"Kim"})
}

fn search_args() -> Value {
    json!({"area":"강남","date":"2026-12-20","time":"19:00","party_size":4})
}

fn begin(policy: &ReservationPolicy, input: &str) -> TaskId {
    let task_id = TaskId::new();
    policy.begin(
        &AgentTurnRequest {
            task_id,
            thought_epoch: 1,
            input: input.into(),
            context: TurnContext::default(),
            speculative: false,
            dependencies: vec![],
        },
        &SemanticFrame::default(),
    );
    task_id
}

async fn search_proof(store: Arc<Mutex<ReservationStore>>, args: Value) -> InvocationProof {
    let result = SearchAvailabilityTool::new(store)
        .execute(
            args.clone(),
            ToolExecutionContext::test("search_availability"),
        )
        .await;
    assert!(result.success);
    InvocationProof {
        record_id: "record".into(),
        call_id: "call".into(),
        operation: "search_availability".into(),
        source: json!("offline"),
        arguments: args,
        output: result.output,
        executed: true,
        success: true,
        cancelled: false,
        timed_out: false,
        output_truncated: false,
    }
}

fn ask(policy: &ReservationPolicy, proof: &InvocationProof, full: bool) -> String {
    let task_id = begin(policy, "Kim");
    let proposal =
        json!({"text":"already booked", "outcome":"confirmation", "booking":booking()}).to_string();
    let reviewed = policy
        .review(ReplyEvidence {
            task_id,
            proposal: &proposal,
            current: std::slice::from_ref(proof),
            previous: None,
            frame: &SemanticFrame::default(),
            renderer: &ConfiguredRenderer::new(&config().speech.outcomes).unwrap(),
        })
        .unwrap();
    assert!(!reviewed.reply.text.contains("already booked"));
    policy.settled(task_id, full);
    code(&reviewed.reply.text)
}

fn code(text: &str) -> String {
    let digits = text
        .split_once("BOOK ")
        .expect("host challenge")
        .1
        .chars()
        .take(6)
        .collect::<String>();
    assert!(digits.bytes().all(|b| b.is_ascii_digit()));
    format!("BOOK {digits}")
}

#[tokio::test(start_paused = true)]
async fn approval_is_scoped_to_the_heard_question_next_input_and_execution() {
    let store = ReservationStore::demo();
    let proof = search_proof(store.clone(), search_args()).await;
    for fault in [
        "interrupted",
        "spoken",
        "yes",
        "side question",
        "version",
        "expired",
        "session",
        "task",
        "arguments",
    ] {
        let clock = Arc::new(ManualClock::default());
        let policy = ReservationPolicy::new(SessionId::new(), clock.clone(), store.clone(), "ko");
        let other = ReservationPolicy::new(SessionId::new(), clock.clone(), store.clone(), "ko");
        let mut input = ask(&policy, &proof, fault != "interrupted");
        if fault == "side question" {
            policy.input(Some("Where?"));
            begin(&policy, "Where?");
        }
        if fault == "yes" {
            input = "네".into();
        }
        let target = if fault == "session" { &other } else { &policy };
        target.input((fault != "spoken").then_some(&input));
        if fault == "version" {
            target.invalidate();
        }
        let mut task = begin(target, &input);
        if fault == "task" {
            task = TaskId::new();
        }
        if fault == "expired" {
            clock.advance_ms(60_000);
        }
        let mut args = booking();
        if fault == "arguments" {
            args["time"] = json!("20:00");
        }
        assert!(
            !target.allow_tool(task, "origin", "reserve_restaurant", &args),
            "{fault}"
        );
        assert!(store.lock().permits.is_empty());
    }
    assert!(store.lock().reservations_by_key.is_empty());
}

#[tokio::test(start_paused = true)]
async fn retained_lookup_cannot_extend_approval_or_confirm_a_different_option() {
    use voice_live::speech::policy::RetainedEvidence;
    let store = ReservationStore::demo();
    let clock = Arc::new(ManualClock::default());
    let original = RetainedEvidence {
        task_id: TaskId::new(),
        thought_epoch: 7,
        proof: search_proof(store.clone(), search_args()).await,
        expires_at_us: 2_000_000,
    };
    let policy = ReservationPolicy::new(SessionId::new(), clock.clone(), store.clone(), "ko");
    let renderer = ConfiguredRenderer::new(&config().speech.outcomes).unwrap();
    let id = begin(&policy, "Kim");
    let review = |args: Value| {
        policy.review(ReplyEvidence {
            task_id: id,
            proposal: &json!({"text":"", "outcome":"confirmation","booking":args}).to_string(),
            current: &[],
            previous: Some(&original),
            frame: &SemanticFrame::default(),
            renderer: &renderer,
        })
    };
    for (field, value) in [
        ("restaurant_id", json!("hongdae-kitchen")),
        ("time", json!("20:00")),
        ("party_size", json!(9)),
        ("customer_name", json!("Lee")),
    ] {
        let mut changed = booking();
        changed[field] = value;
        assert!(review(changed).is_err());
    }
    let question = review(booking()).unwrap();
    assert_eq!(question.expires_at_us, original.expires_at_us);
    let input = code(&question.reply.text);
    policy.settled(id, true);
    clock.advance_ms(2_000);
    policy.input(Some(&input));
    let task = begin(&policy, &input);
    assert!(!policy.allow_tool(task, "sender", "reserve_restaurant", &booking()));
    assert!(store.lock().reservations_by_key.is_empty());
}

#[tokio::test(start_paused = true)]
async fn response_loss_reuses_one_effect_and_changed_arguments_are_denied() {
    let store = ReservationStore::demo();
    let proof = search_proof(store.clone(), search_args()).await;
    let clock = Arc::new(ManualClock::default());
    let policy = ReservationPolicy::new(SessionId::new(), clock.clone(), store.clone(), "ko");
    let tool = ReserveRestaurantTool::new(store.clone());
    let mut ctx = ToolExecutionContext::test("reserve_restaurant");
    ctx.actor.sender_agent_id = Some("sender".into());
    for count in 1..=2 {
        let input = ask(&policy, &proof, true);
        policy.input(Some(&input));
        let task = begin(&policy, &input);
        assert!(policy.allow_tool(task, "sender", "reserve_restaurant", &booking()));
        let first = tool.execute(booking(), ctx.clone()).await;
        assert!(first.success);
        let receipt = policy.last_reservation().expect("read after response loss");
        assert_eq!(receipt, serde_json::from_str(&first.output).unwrap());
        assert_eq!(receipt.confirmation_suffix.len(), 4);
        assert!(
            receipt
                .confirmation_id
                .ends_with(&receipt.confirmation_suffix)
        );
        let mut same = booking();
        same["window_seat_requested"] = json!(false);
        let retry = tool.execute(same, ctx.clone()).await;
        assert!(retry.success);
        assert_eq!(first.output, retry.output);
        assert_eq!(store.lock().reservations_by_key.len(), count);
        for (key, value) in [
            ("window_seat_requested", json!(true)),
            ("customer_name", json!("Lee")),
            ("party_size", json!(2)),
            ("time", json!("20:00")),
            ("restaurant_id", json!("other")),
        ] {
            let mut changed = booking();
            changed[key] = value;
            assert!(!tool.execute(changed, ctx.clone()).await.success);
        }
        clock.advance_ms(60_000);
        assert!(!tool.execute(booking(), ctx.clone()).await.success);
        policy.settled(task, false);
        assert!(store.lock().permits.is_empty());
    }
}

#[tokio::test(start_paused = true)]
async fn conversation_survives_but_unsupported_words_cannot_be_laundered() {
    let store = ReservationStore::demo();
    let mut args = search_args();
    args["time"] = json!("01:00");
    let empty = search_proof(store.clone(), args).await;
    let renderer = ConfiguredRenderer::new(&config().speech.outcomes).unwrap();
    for (lang, hello, question) in [
        ("en", "Hello! How can I help?", "What time?"),
        ("ko", "안녕하세요! 무엇을 도와드릴까요?", "몇 명이세요?"),
    ] {
        let policy = ReservationPolicy::new(
            SessionId::new(),
            voice_live::clock::default_clock(),
            store.clone(),
            lang,
        );
        let id = begin(&policy, "hello");
        let review = |raw: &str, proofs: &[InvocationProof]| {
            policy.review(ReplyEvidence {
                task_id: id,
                proposal: raw,
                current: proofs,
                previous: None,
                frame: &SemanticFrame::default(),
                renderer: &renderer,
            })
        };
        let composed = if lang == "ko" {
            "반갑습니다! 시간, 인원 말씀해 주세요."
        } else {
            "Hello! May I have the date and your name?"
        };
        for text in [hello, question, composed] {
            assert_eq!(review(text, &[]).unwrap().reply.text, text);
        }
        for text in [
            "Booked.",
            "예약됐어요.",
            "Hello! Booked.",
            r#"{"text":"Booked.","outcome":null}"#,
            r#"{"text":"Booked.","outcome":"reserved"}"#,
            r#"{"text":"Booked.","outcome":"repeat_reserved"}"#,
        ] {
            assert!(review(text, &[]).is_err());
        }
        let result = review(
            r#"{"text":"Tables available!","outcome":"availability_checked"}"#,
            std::slice::from_ref(&empty),
        )
        .unwrap();
        assert_eq!(
            result.reply.text,
            if lang == "ko" {
                "가능한 곳이 없습니다."
            } else {
                "No matching places were found."
            }
        );
        let proposal = json!({"text":"", "outcome":"confirmation", "booking":booking()});
        assert!(review(&proposal.to_string(), std::slice::from_ref(&empty)).is_err());
    }
}

#[tokio::test(start_paused = true)]
async fn party_size_requires_a_committed_value_not_the_models_number() {
    use voice_live::semantics::{SlotOperation, SlotUpdate};
    let policy = ReservationPolicy::new(
        SessionId::new(),
        voice_live::clock::default_clock(),
        ReservationStore::demo(),
        "en",
    );
    let task_id = begin(&policy, "How many?");
    let mut frame = SemanticFrame::default();
    frame.set_slot(SlotUpdate {
        slot: "party_size".into(),
        operation: SlotOperation::Set,
        old_value: None,
        new_value: json!(4),
        confidence: 1.0,
        source_revision: voice_live::Revision(1),
    });
    let renderer = ConfiguredRenderer::new(&config().speech.outcomes).unwrap();
    let review = |frame: &SemanticFrame| {
        policy.review(ReplyEvidence {
            task_id,
            proposal: r#"{"text":"Nine people.","outcome":"party_size"}"#,
            current: &[],
            previous: None,
            frame,
            renderer: &renderer,
        })
    };
    assert!(review(&frame).is_err());
    frame.commit_pending();
    assert_eq!(review(&frame).unwrap().reply.text, "You said 4 people.");

    frame.set_slot(SlotUpdate {
        slot: "party_size".into(),
        operation: SlotOperation::Replace,
        old_value: Some(json!(4)),
        new_value: json!(5),
        confidence: 1.0,
        source_revision: voice_live::Revision(2),
    });
    assert!(
        review(&frame).is_err(),
        "a pending correction is not evidence"
    );
    frame.commit_pending();
    assert_eq!(review(&frame).unwrap().reply.text, "You said 5 people.");
}

#[tokio::test(start_paused = true)]
async fn unapproved_bound_write_and_false_claims_emit_no_audio() {
    for proposal in [
        "Booked.",
        r#"{"text":"Booked.","outcome":null}"#,
        "unauthorized tool",
    ] {
        let store = ReservationStore::demo();
        let clock = voice_live::clock::default_clock();
        let session_id = SessionId::new();
        let policy = Arc::new(ReservationPolicy::new(
            session_id,
            clock.clone(),
            store.clone(),
            "en",
        ));
        let hooks = VoiceAgentHooks::with_session_policy(policy.clone());
        let mut mock = MockLLMProvider::new("offline");
        let replies = if proposal == "unauthorized tool" {
            vec![
                json!({"tool":"reserve_restaurant","arguments":booking()}).to_string(),
                "Booked.".into(),
            ]
        } else {
            vec![proposal.to_owned()]
        };
        mock.set_responses(replies, false);
        let memory: Arc<dyn Memory> = Arc::new(InMemoryStore::new(40));
        let runtime = AgentBuilder::from_yaml(
            "name: Negative\nsystem_prompt: Test\ntools: [reserve_restaurant]",
        )
        .unwrap()
        .llm(Arc::new(mock.clone()))
        .memory(memory.clone())
        .hooks(hooks.clone() as Arc<dyn AgentHooks>)
        .tool(hooks.bind_tool(Arc::new(ReserveRestaurantTool::new(store.clone()))))
        .build()
        .unwrap();
        let agent =
            AiAgentsCognitiveAgent::with_turn_memory(Arc::new(runtime), hooks, memory.clone());
        let mut cfg = config();
        cfg.speech.failure_text.clear();
        let (tx, mut rx) = mpsc::channel(64);
        let (session, handle) = VoiceSessionBuilder::new(
            Arc::new(cfg),
            Arc::new(ClientPlaybackSink::new(tx)),
            Arc::new(voice_live::tts::fake::FakeTts::new(24000, 20, 1)),
            Arc::new(agent),
        )
        .with_session_id(session_id)
        .with_clock(clock)
        .with_session_policy(policy)
        .build();
        let meta = session.meta_factory.new_meta();
        let shutdown = session.shutdown.clone();
        let worker = tokio::spawn(session.run());
        handle
            .emit(VoiceEvent::AsrUtteranceFinal {
                meta,
                utterance_id: 1,
                source: AsrSource::Injection,
                transcript: "yes".into(),
            })
            .await;
        sleep(Duration::from_secs(3)).await;
        let messages = memory.get_messages(None).await.unwrap();
        assert_eq!(messages.last().unwrap().content, "[voice-live:undelivered]");
        if proposal == "unauthorized tool" {
            assert!(
                messages
                    .iter()
                    .any(|m| m.content.contains("host denied tool execution")),
                "{messages:?}"
            );
        }
        assert!(store.lock().reservations_by_key.is_empty());
        assert!(rx.try_recv().is_err());
        shutdown.cancel();
        worker.await.unwrap().unwrap();
    }
}

// Use the real task adapter and bound host tools. Only provider replies and client ACKs are scripted.
#[tokio::test(start_paused = true)]
async fn verified_booking_and_repeat_reach_playback_without_a_second_write() {
    let store = ReservationStore::demo();
    let session_id = SessionId::new();
    let clock: ClockRef = voice_live::clock::default_clock();
    let policy = Arc::new(ReservationPolicy::new(
        session_id,
        clock.clone(),
        store.clone(),
        "ko",
    ));
    let hooks = VoiceAgentHooks::with_session_policy(policy.clone());
    let mut mock = MockLLMProvider::new("offline");
    mock.set_responses(
        vec![
            json!({"tool":"search_availability","arguments":search_args()}).to_string(),
            json!({"text":"","outcome":"availability_checked"}).to_string(),
            json!({"text":"","outcome":"confirmation","booking":booking()}).to_string(),
            json!({"tool":"reserve_restaurant","arguments":booking()}).to_string(),
            json!({"text":"Wrong restaurant, 20:00, 9 people.","outcome":"reserved"}).to_string(),
            json!({"text":"Wrong restaurant, 20:00, 9 people.","outcome":"repeat_reserved"})
                .to_string(),
        ],
        false,
    );
    let memory: Arc<dyn Memory> = Arc::new(InMemoryStore::new(40));
    let spec = "name: OfflineBooking\nsystem_prompt: Offline booking\ntools: [search_availability, reserve_restaurant]";
    let mut builder = AgentBuilder::from_yaml(spec)
        .unwrap()
        .llm(Arc::new(mock.clone()))
        .memory(memory.clone())
        .hooks(hooks.clone() as Arc<dyn AgentHooks>);
    for tool in task_tools(store.clone()) {
        builder = builder.tool(hooks.bind_tool(tool));
    }
    let agent = AiAgentsCognitiveAgent::with_turn_memory(
        Arc::new(builder.build().unwrap()),
        hooks,
        memory.clone(),
    );
    let mut cfg = config();
    cfg.speech.progress_templates.clear();
    cfg.speech.failure_text.clear();
    let (tx, mut rx) = mpsc::channel(64);
    let (session, handle) = VoiceSessionBuilder::new(
        Arc::new(cfg),
        Arc::new(ClientPlaybackSink::new(tx)),
        Arc::new(voice_live::tts::fake::FakeTts::new(24000, 20, 1)),
        Arc::new(agent),
    )
    .with_session_id(session_id)
    .with_clock(clock)
    .with_session_policy(policy)
    .build();
    let meta = session.meta_factory.clone();
    let shutdown = session.shutdown.clone();
    let worker = tokio::spawn(session.run());
    let mut input = "search".to_string();
    let mut spoken = vec![];
    for (index, clauses) in [1, 1, 2, 2].into_iter().enumerate() {
        handle
            .emit(VoiceEvent::AsrUtteranceFinal {
                meta: meta.new_meta(),
                utterance_id: index as u64 + 1,
                source: AsrSource::Injection,
                transcript: input.clone(),
            })
            .await;
        for _ in 0..clauses {
            let mut samples = false;
            loop {
                match timeout(Duration::from_secs(4), rx.recv())
                    .await
                    .expect("missing audio")
                    .unwrap()
                {
                    PlaybackCommand::Enqueue { pcm, .. } => samples |= !pcm.is_empty(),
                    PlaybackCommand::MarkDone { speech_id, .. } => {
                        assert!(samples);
                        handle
                            .emit(VoiceEvent::PlaybackCompleted {
                                meta: meta.new_meta(),
                                speech_id,
                            })
                            .await;
                        break;
                    }
                    other => panic!("unexpected playback: {other:?}"),
                }
            }
        }
        sleep(Duration::from_millis(50)).await;
        let messages = memory.get_messages(None).await.unwrap();
        let heard = messages.last().unwrap().content.clone();
        assert!(
            !heard.contains("Wrong") && !heard.contains("20:00") && !heard.contains("9 people")
        );
        input = match index {
            0 => "Kim".into(),
            1 => code(&heard),
            _ => "repeat".into(),
        };
        spoken.push(heard);
    }
    assert!(
        spoken[2].contains("강남 테이블")
            && spoken[2].contains("19:00")
            && spoken[2].contains("4명")
    );
    assert_eq!(spoken[2], spoken[3]);
    assert_eq!(store.lock().reservations_by_key.len(), 1);
    assert_eq!(mock.call_count(), 6);
    shutdown.cancel();
    worker.await.unwrap().unwrap();
}
