//! Characterize the single-main session with scripted semantics, task streams, TTS and playback reports.

use super::*;
use crate::agent::mock::{FakeAgent, TimedCognitiveEvent};
use crate::agent::{AgentTurnStream, CognitiveEvent};
use crate::interaction::SemanticUpdate;
use crate::semantics::SlotOperation;
use crate::speech::render::InvocationProof;
use parking_lot::Mutex;
use serde_json::json;
use tokio::time::{Instant, advance, timeout};

#[path = "managed.rs"]
mod managed;

const LOOKUP: &str = "토요일 저녁 7시 강남 네 명 자리 찾아줘";
const FIRST: &str = "몇 명이었지?";
const SECOND: &str = "강남이라고 했지?";
const RESULT: &str = "19시 조회 결과입니다.";
const PROGRESS: &str = "Checking your request.";

// Each invocation has its own recorder, even if two requests produce identical text.
#[derive(Default)]
struct Scripts {
    next: Mutex<VecDeque<FakeAgent>>,
    started: Mutex<Vec<Arc<crate::agent::mock::AgentRecorder>>>,
    resolutions: Mutex<Vec<(TaskId, TurnResolution)>>,
}

impl Scripts {
    fn last_request(&self) -> AgentTurnRequest {
        self.started
            .lock()
            .last()
            .unwrap()
            .requests()
            .pop()
            .unwrap()
    }
}

#[async_trait::async_trait]
impl CognitiveAgent for Scripts {
    async fn start_turn(&self, request: AgentTurnRequest) -> Result<Box<dyn AgentTurnStream>> {
        let script = self.next.lock().pop_front().expect("unexpected execution");
        self.started.lock().push(script.recorder());
        script.start_turn(request).await
    }

    fn resolve_turn(&self, id: TaskId, resolution: TurnResolution) {
        self.resolutions.lock().push((id, resolution));
    }
}

fn decision(slot: &str, value: &str, correction: bool) -> SemanticAssessment {
    let mut result = assessment(
        if correction {
            UserSpeechState::Correction
        } else {
            UserSpeechState::Complete
        },
        Some(true),
    );
    result.updates.push(SemanticUpdate {
        slot: slot.into(),
        operation: if correction {
            SlotOperation::Replace
        } else {
            SlotOperation::Set
        },
        old_value: None,
        new_value: json!(value),
        confidence: 1.0,
    });
    result
}

fn stop() -> SemanticAssessment {
    let mut result = assessment(UserSpeechState::Interruption, Some(true));
    result.stop = true;
    result
}

struct Trial {
    session: VoiceSession,
    scripts: Arc<Scripts>,
    sink: Arc<RecordedPlayback>,
    brain: Arc<TestSemanticBrain>,
    zero: Instant,
    lookup_targets: HashMap<TaskId, serde_json::Value>,
}

impl Trial {
    fn new(progress: bool) -> Self {
        Self::build(progress, None)
    }

    fn build(
        progress: bool,
        work: Option<(
            Arc<dyn crate::session::work::WorkAgent>,
            Arc<crate::session::work::WorkPolicy>,
        )>,
    ) -> Self {
        let mut config = VoiceRuntimeConfig::from_yaml_str(r#"
observability: {event_log: false}
tools:
  effects: {lookup: pure_read}
speech:
  progress_templates:
    lookup: {text: 'Checking your request.', minimum_expected_latency_ms: 1000, expire_after_ms: 12000}
  outcomes:
    found: {operation: lookup, class: factual, receipt_fields: {status: ok}, bindings: [target]}
"#).unwrap();
        if !progress {
            config.speech.progress_templates.clear();
        }
        let scripts = Arc::new(Scripts::default());
        let sink = Arc::new(RecordedPlayback::default());
        let brain = semantic_brain(vec![]);
        let tts = Arc::new(crate::tts::fake::FakeTts::new(24000, 60, 2));
        let builder = if let Some((conversation, policy)) = work {
            config
                .tools
                .effects
                .insert("change".into(), ToolEffect::TransactionalWrite);
            VoiceSessionBuilder::for_work(
                Arc::new(config),
                sink.clone(),
                tts,
                scripts.clone(),
                conversation,
                policy,
            )
        } else {
            VoiceSessionBuilder::new(Arc::new(config), sink.clone(), tts, scripts.clone())
        };
        let (session, _) = builder.with_interaction_brain(brain.clone()).build();
        assert!(session.semantic_mode);
        Self {
            session,
            scripts,
            sink,
            brain,
            zero: Instant::now(),
            lookup_targets: HashMap::new(),
        }
    }

    async fn at(&self, seconds: u64) {
        let due = self.zero + Duration::from_secs(seconds);
        assert!(Instant::now() <= due);
        advance(due - Instant::now()).await;
    }

    async fn send(&mut self, event: VoiceEvent) {
        // Only synthetic inputs. Do not print PCM or raw proof payloads.
        match &event {
            VoiceEvent::TtsAudioChunk { .. } | VoiceEvent::InvocationProof { .. } => {}
            _ => eprintln!("{}us {event:?}", self.session.monotonic_us()),
        }
        self.session.handle_event(event).await.unwrap();
    }

    async fn receive(&mut self) -> VoiceEvent {
        let event = timeout(Duration::from_secs(11), self.session.event_rx.recv())
            .await
            .expect("missing worker event")
            .unwrap();
        self.send(event.clone()).await;
        event
    }

    async fn assess(&mut self, value: SemanticAssessment) {
        self.brain.results.lock().push_back(value);
        self.session.maybe_spawn_semantic();
        let result = timeout(Duration::from_millis(100), self.session.semantic_rx.recv())
            .await
            .unwrap()
            .unwrap();
        if let Ok(key) = self.session.semantic_stop_rx.try_recv() {
            self.session.apply_semantic_stop(&key).await.unwrap();
        }
        self.session.apply_semantic_result(result).await.unwrap();
    }

    async fn utter(&mut self, text: &str, value: SemanticAssessment) {
        self.send(VoiceEvent::AsrUtteranceFinal {
            meta: self.session.new_meta(),
            source: AsrSource::Injection,
            utterance_id: self.session.state.committed_user_turns.len() as u64 + 1,
            transcript: text.into(),
        })
        .await;
        self.assess(value).await;
        advance(Duration::from_millis(600)).await;
        self.session.on_control_tick().await.unwrap();
    }

    async fn start(
        &mut self,
        text: &str,
        value: SemanticAssessment,
        script: FakeAgent,
    ) -> AgentTurnRequest {
        self.scripts.next.lock().push_back(script);
        self.utter(text, value).await;
        let VoiceEvent::AgentStarted {
            task_id,
            thought_epoch,
            ..
        } = self.receive().await
        else {
            panic!("expected a main execution")
        };
        let turn = self.session.state.committed_user_turns.last().unwrap();
        let request = self.scripts.last_request();
        eprintln!(
            "commit {} at {}us -> {task_id} epoch {thought_epoch}",
            turn.turn_id, turn.committed_at_us
        );
        assert_eq!(request.input, text);
        assert_eq!(turn.transcript, text);
        assert_eq!(
            request.context.idempotency_key,
            format!("voice-turn-{}", turn.turn_id)
        );
        assert_eq!(
            (request.task_id, request.thought_epoch),
            (task_id, thought_epoch)
        );
        assert_eq!(
            self.session.active_tasks[&task_id].kind,
            ActiveTaskKind::MainTurn
        );
        request
    }

    async fn lookup(
        &mut self,
        text: &str,
        slot: &str,
        target: &str,
        reply: &str,
        delay: u64,
    ) -> AgentTurnRequest {
        let script = FakeAgent::scripted_only(vec![
            TimedCognitiveEvent {
                after_ms: 0,
                event: CognitiveEvent::ToolStarted {
                    tool: "lookup".into(),
                    args: json!({"target":target}),
                },
            },
            TimedCognitiveEvent {
                after_ms: delay,
                event: CognitiveEvent::ToolCompleted {
                    tool: "lookup".into(),
                    success: true,
                    output: json!({"status":"ok", "target":target}).to_string(),
                },
            },
            TimedCognitiveEvent {
                after_ms: 0,
                event: CognitiveEvent::Final {
                    text: json!({"text":reply,"outcome":"found"}).to_string(),
                },
            },
        ]);
        let request = self
            .start(
                text,
                decision(
                    slot,
                    target,
                    !self.session.state.committed_user_turns.is_empty(),
                ),
                script,
            )
            .await;
        let VoiceEvent::ToolStarted {
            task_id,
            thought_epoch,
            args,
            ..
        } = self.receive().await
        else {
            panic!("lookup did not start")
        };
        assert_eq!(
            (task_id, thought_epoch),
            (request.task_id, request.thought_epoch)
        );
        assert_eq!(args["target"], target);
        assert!(
            self.lookup_targets
                .insert(task_id, args["target"].clone())
                .is_none()
        );
        if self.scripts.started.lock().len() == 1 {
            self.zero = Instant::now();
        }
        request
    }

    async fn first(&mut self) -> AgentTurnRequest {
        self.lookup(LOOKUP, "time", "19", RESULT, 10000).await
    }

    async fn returned(&mut self, request: &AgentTurnRequest) {
        let VoiceEvent::ToolCompleted {
            task_id,
            thought_epoch,
            output,
            ..
        } = self.receive().await
        else {
            panic!("missing completion")
        };
        assert_eq!(
            (task_id, thought_epoch),
            (request.task_id, request.thought_epoch)
        );
        let target = self
            .lookup_targets
            .remove(&task_id)
            .expect("missing lookup start");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&output).unwrap()["target"],
            target
        );
        let call_id = format!("lookup-{task_id}");
        eprintln!("{}us proof for {call_id}", self.session.monotonic_us());
        self.send(VoiceEvent::InvocationProof {
            meta: self.session.new_meta(),
            task_id,
            thought_epoch,
            proof: InvocationProof {
                record_id: format!("proof-{task_id}"),
                call_id,
                operation: "lookup".into(),
                source: json!("fixture"),
                arguments: json!({"target":target}),
                output,
                executed: true,
                success: true,
                timed_out: false,
                cancelled: false,
                output_truncated: false,
            },
        })
        .await;
        self.final_for(task_id).await;
    }

    async fn final_for(&mut self, id: TaskId) {
        assert!(
            matches!(self.receive().await, VoiceEvent::AgentFinal {task_id, ..} if task_id == id)
        );
    }

    async fn late(&mut self, request: &AgentTurnRequest) {
        let id = request.task_id;
        let epoch = request.thought_epoch;
        assert!(!self.session.is_task_result_current(id, epoch));
        eprintln!(
            "{}us retired source {id} epoch {epoch}",
            self.session.monotonic_us()
        );
        let active = self.session.state.active_speech_id;
        let queued = self.session.pending_speech.len();
        // A physical backend can finish even though the task runner dropped its stream.
        self.send(VoiceEvent::ToolCompleted {
            meta: self.session.new_meta(),
            task_id: id,
            thought_epoch: epoch,
            tool: "lookup".into(),
            success: true,
            output: "late".into(),
        })
        .await;
        self.send(VoiceEvent::AgentFinal {
            meta: self.session.new_meta(),
            task_id: id,
            thought_epoch: epoch,
            text: RESULT.into(),
        })
        .await;
        assert_eq!(self.session.state.active_speech_id, active);
        assert_eq!(self.session.pending_speech.len(), queued);
        assert!(!self.session.turn_speech.contains_key(&id));
    }

    async fn playing(&mut self, owner: Option<TaskId>, text: &str) -> SpeechId {
        let id = self
            .session
            .state
            .active_speech_id
            .expect("no authorized speech");
        let record = &self.session.speech_records[&id];
        assert_eq!((record.owner, record.text.as_str()), (owner, text));
        eprintln!(
            "{}us speech {id} owner {owner:?}: {text}",
            self.session.monotonic_us()
        );
        loop {
            match self.receive().await {
                VoiceEvent::TtsAudioChunk { speech_id, .. } => assert_eq!(speech_id, id),
                VoiceEvent::TtsAudioDone { speech_id, .. } if speech_id == id => break,
                other => panic!("unexpected event {other:?}"),
            }
        }
        assert!(self.sink.0.lock().iter().any(
            |cmd| matches!(cmd, PlaybackCommand::Enqueue {speech_id, ..} if *speech_id == id)
        ));
        self.send(VoiceEvent::PlaybackProgress {
            meta: self.session.new_meta(),
            speech_id: id,
            played_samples: 1440,
        })
        .await;
        assert_eq!(self.session.speech_records[&id].confirmed_samples, 1440);
        assert!(!self.session.audible_ledger.is_settled(id));
        id
    }

    async fn ack(&mut self, speech_id: SpeechId) {
        self.send(VoiceEvent::PlaybackCompleted {
            meta: self.session.new_meta(),
            speech_id,
        })
        .await;
    }

    async fn delivered(&mut self, id: TaskId, text: &str) -> SpeechId {
        let speech = self.playing(Some(id), text).await;
        self.ack(speech).await;
        let heard = self.session.audible_ledger.history().last().unwrap();
        assert_eq!(heard.speech_id, speech);
        assert!(heard.is_complete());
        assert_eq!(heard.heard_text(), text);
        speech
    }

    async fn question(&mut self, input: &str, reply: &str) -> TaskId {
        let request = self
            .start(
                input,
                assessment(UserSpeechState::Complete, Some(true)),
                FakeAgent::finalizing(reply),
            )
            .await;
        self.final_for(request.task_id).await;
        request.task_id
    }

    async fn questions(&mut self, count: usize) {
        for (at, input, reply) in [(2, FIRST, "네 명입니다."), (5, SECOND, "강남입니다.")]
            .into_iter()
            .take(count)
        {
            self.at(at).await;
            let id = self.question(input, reply).await;
            self.delivered(id, reply).await;
            assert!(self.zero.elapsed() < Duration::from_secs(10));
        }
    }

    async fn finish(mut self, expected: usize) {
        assert!(self.session.active_tasks.is_empty());
        assert!(self.session.turn_speech.is_empty());
        assert!(self.session.speech_records.is_empty());
        assert!(self.session.pending_speech.is_empty());
        self.session.shutdown_active_work().await;
        let resolutions = self.scripts.resolutions.lock();
        let started = self.scripts.started.lock();
        assert_eq!(started.len(), expected);
        assert_eq!(resolutions.len(), expected);
        for cancelled in self.lookup_targets.keys() {
            assert!(resolutions.contains(&(*cancelled, TurnResolution::Discard)));
        }
        eprintln!("resolutions: {resolutions:?}");
        for run in started.iter() {
            let request = &run.requests()[0];
            assert_eq!(
                resolutions
                    .iter()
                    .filter(|(id, _)| *id == request.task_id)
                    .count(),
                1
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn uninterrupted_lookup_returns_once_without_a_wakeup_turn() {
    let mut t = Trial::new(false);
    let original = t.first().await;
    t.returned(&original).await;
    assert!(t.zero.elapsed() >= Duration::from_secs(10));
    t.delivered(original.task_id, RESULT).await;
    t.late(&original).await;
    assert_eq!(t.session.audible_ledger.history().len(), 1);
    t.finish(1).await;
}

#[tokio::test(start_paused = true)]
async fn progress_alone_does_not_cancel_the_lookup() {
    let mut t = Trial::new(true);
    let original = t.first().await;
    let speech = t.playing(None, PROGRESS).await;
    t.at(7).await;
    t.ack(speech).await;
    t.returned(&original).await;
    t.delivered(original.task_id, RESULT).await;
    t.finish(1).await;
}

#[tokio::test(start_paused = true)]
async fn first_side_question_retires_the_lookup_even_if_both_answers_play() {
    for count in 1..=2 {
        let mut t = Trial::new(false);
        let original = t.first().await;
        let token = t.session.active_tasks[&original.task_id]
            .cancellation
            .clone();
        t.questions(count).await;
        assert!(token.is_cancelled());
        assert!(
            t.scripts
                .resolutions
                .lock()
                .contains(&(original.task_id, TurnResolution::Discard))
        );
        t.at(10).await;
        t.late(&original).await;
        assert_eq!(t.session.audible_ledger.history().len(), count);
        t.finish(count + 1).await;
    }
}

#[tokio::test(start_paused = true)]
async fn stop_consumes_the_correction_and_cancels_even_a_silent_lookup() {
    for (progress, correct) in [(false, false), (true, false), (true, true)] {
        let mut t = Trial::new(progress);
        let original = t.first().await;
        let speech = if progress {
            Some(t.playing(None, PROGRESS).await)
        } else {
            None
        };
        t.at(7).await;
        let mut value = if correct {
            decision("time", "20", true)
        } else {
            stop()
        };
        value.stop = true;
        t.utter(
            if correct {
                "그만, 7시 말고 8시로"
            } else {
                "설명만 멈춰"
            },
            value,
        )
        .await;
        if let Some(speech_id) = speech {
            assert!(t.sink.0.lock().iter().any(|cmd| matches!(
                cmd,
                PlaybackCommand::Abort {
                    reason: InterruptionReason::HardStop,
                    ..
                }
            )));
            t.send(VoiceEvent::PlaybackInterrupted {
                meta: t.session.new_meta(),
                speech_id,
                played_samples: 1440,
                reason: InterruptionReason::HardStop,
            })
            .await;
        }
        assert_eq!(t.session.state.committed_user_turns.len(), 1);
        assert_eq!(
            t.session.state.semantic_frame.slot_value("time"),
            Some(&json!("19"))
        );
        t.at(10).await;
        t.late(&original).await;
        assert!(
            t.scripts
                .resolutions
                .lock()
                .contains(&(original.task_id, TurnResolution::Discard))
        );
        t.finish(1).await;
    }
}

#[tokio::test(start_paused = true)]
async fn stopped_audio_partial_suppresses_the_same_utterances_corrected_final() {
    let mut t = Trial::new(true);
    let original = t.first().await;
    let speech_id = t.playing(None, PROGRESS).await;
    t.at(7).await;
    t.send(VoiceEvent::LocalSpeechStarted {
        meta: t.session.new_meta(),
        vad_probability: 1.0,
    })
    .await;
    t.send(VoiceEvent::AsrPartial {
        meta: t.session.new_meta(),
        utterance_id: 1,
        revision: Revision(1),
        hypothesis: "그만".into(),
    })
    .await;
    t.assess(stop()).await;
    assert_eq!(t.session.suppressed_audio_watermark, Some(1));
    t.send(VoiceEvent::PlaybackInterrupted {
        meta: t.session.new_meta(),
        speech_id,
        played_samples: 1440,
        reason: InterruptionReason::HardStop,
    })
    .await;
    t.send(VoiceEvent::AsrUtteranceFinal {
        meta: t.session.new_meta(),
        source: AsrSource::Audio,
        utterance_id: 1,
        transcript: "그만, 8시로 바꿔줘".into(),
    })
    .await;
    t.send(VoiceEvent::LocalSpeechEnded {
        meta: t.session.new_meta(),
        duration_ms: 500,
    })
    .await;
    advance(Duration::from_millis(1200)).await;
    t.session.on_control_tick().await.unwrap();
    assert!(t.session.semantic_snapshot().is_none());
    assert_eq!(t.session.state.committed_user_turns.len(), 1);
    t.at(10).await;
    t.late(&original).await;
    t.finish(1).await;
}

#[tokio::test(start_paused = true)]
async fn corrected_lookup_is_a_new_main_and_old_results_cannot_replace_it() {
    for delay in [500, 3500] {
        let mut t = Trial::new(false);
        let original = t.first().await;
        t.at(7).await;
        let latest = t
            .lookup(
                "7시 말고 8시로",
                "time",
                "20",
                "20시 조회 결과입니다.",
                delay,
            )
            .await;
        assert_ne!(latest.task_id, original.task_id);
        let corrected = &t.session.state.semantic_frame.slots["time"];
        assert_eq!(corrected.value, json!("20"));
        assert_eq!(
            corrected.status,
            crate::semantics::SemanticValueStatus::Committed
        );
        if delay > 1000 {
            t.at(10).await;
            t.late(&original).await;
        }
        t.returned(&latest).await;
        t.delivered(latest.task_id, "20시 조회 결과입니다.").await;
        if delay < 1000 {
            t.at(10).await;
            t.late(&original).await;
        }
        assert_eq!(t.session.audible_ledger.history().len(), 1);
        t.finish(2).await;
    }
}

#[tokio::test(start_paused = true)]
async fn withdrawn_candidate_leaves_the_original_execution_intact() {
    for arrives_during_speech in [false, true] {
        let mut t = Trial::new(false);
        let original = t.first().await;
        t.at(7).await;
        if arrives_during_speech {
            t.send(VoiceEvent::LocalSpeechStarted {
                meta: t.session.new_meta(),
                vad_probability: 1.0,
            })
            .await;
        }
        t.send(VoiceEvent::AsrPartial {
            meta: t.session.new_meta(),
            utterance_id: 1,
            revision: Revision(1),
            hypothesis: "8시로".into(),
        })
        .await;
        t.assess(decision("time", "20", true)).await;
        assert!(t.session.semantic_pending_updates.is_some());
        if arrives_during_speech {
            t.returned(&original).await;
            assert!(t.session.state.active_speech_id.is_none());
            assert!(t.session.turn_speech.contains_key(&original.task_id));
            assert!(t.session.audible_ledger.history().is_empty());
        }
        t.send(VoiceEvent::AsrStreamReset {
            meta: t.session.new_meta(),
            generation: 2,
        })
        .await;
        assert!(t.session.semantic_pending_updates.is_none());
        if arrives_during_speech {
            t.send(VoiceEvent::LocalSpeechEnded {
                meta: t.session.new_meta(),
                duration_ms: 3000,
            })
            .await;
            advance(Duration::from_millis(600)).await;
            t.session.on_control_tick().await.unwrap();
        } else {
            assert!(
                t.session
                    .is_task_result_current(original.task_id, original.thought_epoch)
            );
            t.returned(&original).await;
        }
        let unchanged = &t.session.state.semantic_frame.slots["time"];
        assert_eq!(unchanged.value, json!("19"));
        assert_eq!(
            unchanged.status,
            crate::semantics::SemanticValueStatus::Committed
        );
        t.delivered(original.task_id, RESULT).await;
        t.finish(1).await;
    }
}

#[tokio::test(start_paused = true)]
async fn compound_stop_after_questions_does_not_recover_the_lost_lookup() {
    let mut t = Trial::new(false);
    let original = t.first().await;
    t.questions(2).await;
    t.at(7).await;
    let mut change = decision("time", "20", true);
    change.stop = true;
    t.utter("그만, 7시 말고 8시로", change).await;
    assert_eq!(
        t.session.state.semantic_frame.slot_value("time"),
        Some(&json!("19"))
    );
    assert_eq!(t.session.state.committed_user_turns.len(), 3);
    // With no speech or work left to stop, the words survive until hard silence,
    // but the stop assessment has already returned without applying its slot update.
    t.scripts
        .next
        .lock()
        .push_back(FakeAgent::finalizing("Which time?"));
    advance(Duration::from_millis(600)).await;
    t.session.on_control_tick().await.unwrap();
    let VoiceEvent::AgentStarted { task_id, .. } = t.receive().await else {
        panic!("missing fallback turn")
    };
    let request = t.scripts.last_request();
    assert_eq!(request.input, "그만, 7시 말고 8시로");
    assert_eq!(request.task_id, task_id);
    assert_eq!(
        t.session.state.semantic_frame.slot_value("time"),
        Some(&json!("19"))
    );
    t.final_for(task_id).await;
    t.delivered(task_id, "Which time?").await;
    t.at(10).await;
    t.late(&original).await;
    assert_eq!(t.session.audible_ledger.history().len(), 3);
    t.finish(4).await;
}

#[tokio::test(start_paused = true)]
async fn shipment_recall_and_replacement_both_retire_the_original() {
    for replace in [false, true] {
        let mut t = Trial::new(false);
        let first = t
            .lookup("Track order A", "order", "A", "In transit.", 10000)
            .await;
        t.at(2).await;
        if replace {
            let second = t
                .lookup("Track B instead", "order", "B", "In transit.", 500)
                .await;
            t.returned(&second).await;
            t.delivered(second.task_id, "In transit.").await;
        } else {
            let id = t.question("Which order?", "Order A.").await;
            t.delivered(id, "Order A.").await;
        }
        assert_eq!(
            t.session.state.semantic_frame.slot_value("order"),
            Some(&json!(if replace { "B" } else { "A" }))
        );
        t.at(10).await;
        t.late(&first).await;
        t.finish(2).await;
    }
}

#[tokio::test(start_paused = true)]
async fn stopping_ordinary_speech_neither_starts_a_lookup_nor_commits_the_stop() {
    let mut t = Trial::new(false);
    let id = t.question("Tell me something", "One short answer.").await;
    let speech_id = t.playing(Some(id), "One short answer.").await;
    t.at(2).await;
    t.utter("Just listen for a moment", stop()).await;
    assert!(t.sink.0.lock().iter().any(|c| matches!(
        c,
        PlaybackCommand::Abort {
            reason: InterruptionReason::HardStop,
            ..
        }
    )));
    t.send(VoiceEvent::PlaybackInterrupted {
        meta: t.session.new_meta(),
        speech_id,
        played_samples: 1440,
        reason: InterruptionReason::HardStop,
    })
    .await;
    assert_eq!(t.session.state.committed_user_turns.len(), 1);
    assert!(!t.session.audible_ledger.history()[0].is_complete());
    t.finish(1).await;
}

#[tokio::test(start_paused = true)]
async fn same_words_and_late_acks_cannot_complete_a_different_reply() {
    let mut t = Trial::new(false);
    let text = "One short answer.";
    let first = t.question("Tell me something", text).await;
    let old = t.playing(Some(first), text).await;
    t.at(2).await;
    let second = t.question("And again?", text).await;
    let current = t.playing(Some(second), text).await;
    assert_ne!(old, current);
    for id in [old, old, SpeechId::new()] {
        t.ack(id).await;
    }
    assert_eq!(t.session.state.active_speech_id, Some(current));
    assert!(t.session.turn_speech.contains_key(&second));
    t.ack(current).await;
    t.ack(current).await;
    let history = t.session.audible_ledger.history();
    assert_eq!(history.len(), 2);
    assert!(matches!(history[0].heard, Heard::Partial { .. }));
    assert!(history[1].is_complete());
    let prefix = history[0].heard_text();
    assert!(!prefix.is_empty() && prefix != text);
    let expected = TurnResolution::Audible {
        final_text: text.into(),
        heard: render_heard_turn(&[(text, history[0].heard)]),
    };
    assert!(t.scripts.resolutions.lock().contains(&(first, expected)));
    t.finish(2).await;
}
