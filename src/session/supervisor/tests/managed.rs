use super::*;
use crate::interaction::ExpectedAnswerType;
use crate::session::work::*;
use crate::speech::policy::ReviewedReply;
use serde_json::Value;
use uuid::Uuid;

#[cfg(feature = "framework")]
#[path = "managed_framework.rs"]
mod framework;

#[async_trait::async_trait]
impl WorkAgent for Scripts {
    fn check_binding(&self, _: Role, _: &Arc<WorkPolicy>) -> Result<()> {
        Ok(())
    }
    async fn settle_execution(&self, id: TaskId, original: Option<&str>) -> Result<()> {
        self.resolve_turn(id, TurnResolution::Discard);
        if original == Some("stalled") {
            std::future::pending::<()>().await;
        }
        anyhow::ensure!(original != Some("fault"), "injected restore failure");
        Ok(())
    }
}

#[derive(Default)]
struct Host {
    actions: Mutex<VecDeque<Decision>>,
    question: Mutex<Option<Question>>,
    receipt: Mutex<Option<Uuid>>,
    fact: Mutex<Option<(WorkVersion, Value)>>,
    attempts: Mutex<Vec<Uuid>>,
    shipment: bool,
}

impl WorkHost for Host {
    fn decide(&self, input: WorkInput<'_>) -> Decision {
        *self.question.lock() = input.question;
        self.actions.lock().pop_front().unwrap_or(Decision {
            action: input.work.map_or(WorkAction::Delegate, WorkAction::Revise),
            speech: SpeechPreference::Unchanged,
        })
    }
    fn conditions(&self, frame: &SemanticFrame) -> Option<Conditions> {
        let lookup = if self.shipment {
            frame.slot_value("order")?.clone()
        } else {
            json!([frame.slot_value("time")?, frame.slot_value("filter")])
        };
        Some(Conditions {
            lookup,
            approval: json!(frame.slot_value("name")),
        })
    }
    fn current(&self, _: Execution) -> bool {
        true
    }
    fn facts(&self, version: WorkVersion) -> Option<Value> {
        self.fact
            .lock()
            .as_ref()
            .filter(|(v, _)| *v == version)
            .map(|(_, value)| value.clone())
    }
    fn review(&self, execution: Execution, e: ReplyEvidence<'_>) -> Result<ReviewedReply> {
        let (reply, source) = if let Some(previous) = e.previous {
            (
                e.renderer.render(
                    &json!({"text":RESULT,"outcome":"found"}).to_string(),
                    std::slice::from_ref(&previous.proof),
                )?,
                ReplySource::Previous,
            )
        } else {
            let mut reply = e.renderer.render(e.proposal, e.current)?;
            if let (Some(version), [record]) = (execution.version, e.current)
                && reply.records.contains(&record.record_id)
                && record.usable()
            {
                let receipt: Value = serde_json::from_str(&record.output)?;
                *self.fact.lock() = Some((version, receipt));
            }
            if execution.role == Role::Work && reply.text == "Approve?" {
                reply.question = Some(ExpectedAnswerType::YesNo);
            }
            (reply, ReplySource::Current)
        };
        Ok(ReviewedReply {
            reply,
            source,
            expires_at_us: 30_000_000,
        })
    }
    fn authorize(&self, e: Execution, _: &str, tool: &str, args: &Value) -> Option<Uuid> {
        if tool == "lookup" {
            return Some(Uuid::new_v4());
        }
        if e.answer.is_none() || args != &json!({"value":1}) {
            return None;
        }
        let key = Uuid::new_v4();
        self.attempts.lock().push(key);
        Some(key)
    }
    fn effect(&self, id: Uuid) -> Effect {
        if *self.receipt.lock() == Some(id) {
            Effect::Confirmed
        } else {
            Effect::Unknown
        }
    }
}

struct Rig {
    t: Trial,
    host: Arc<Host>,
    chat: Arc<Scripts>,
    policy: Arc<WorkPolicy>,
}
impl Rig {
    fn new(progress: bool, shipment: bool) -> Self {
        let host = Arc::new(Host {
            shipment,
            ..Host::default()
        });
        let chat = Arc::new(Scripts::default());
        let policy = WorkPolicy::new(host.clone());
        let t = Trial::build(progress, Some((chat.clone(), policy.clone())));
        Self {
            t,
            host,
            chat,
            policy,
        }
    }
    fn version(&self) -> WorkVersion {
        self.t.session.work_version().unwrap()
    }
    fn propose(&self, action: WorkAction, speech: SpeechPreference) {
        self.host
            .actions
            .lock()
            .push_back(Decision { action, speech });
    }
    async fn act(&mut self, action: WorkAction) {
        self.propose(action, SpeechPreference::Unchanged);
        self.t
            .utter("input", assessment(UserSpeechState::Complete, Some(true)))
            .await;
    }
    async fn chat(&mut self, action: WorkAction, input: &str, reply: &str) -> TaskId {
        self.chat
            .next
            .lock()
            .push_back(FakeAgent::finalizing(reply));
        self.propose(action, SpeechPreference::Unchanged);
        self.t
            .utter(input, assessment(UserSpeechState::Complete, Some(true)))
            .await;
        let VoiceEvent::AgentStarted { task_id, .. } = self.t.receive().await else {
            panic!("missing chat")
        };
        self.t.final_for(task_id).await;
        task_id
    }
    async fn close(mut self, expected: u64) {
        self.t.session.shutdown_active_work().await;
        let metrics = &self.t.session.metrics;
        assert_eq!(
            metrics.counter("voice_execution_registered_total"),
            expected
        );
        assert_eq!(
            metrics.counter("voice_execution_resolution_total"),
            expected
        );
        assert_eq!(
            metrics.counter("voice_execution_settled_total")
                + metrics.counter("voice_execution_isolated_total"),
            expected
        );
        assert!(self.t.session.active_tasks.is_empty());
        assert!(self.t.session.turn_speech.is_empty());
    }
}

impl Rig {
    async fn ask(&mut self) -> Question {
        self.t
            .scripts
            .next
            .lock()
            .push_back(FakeAgent::finalizing("Approve?"));
        self.t.utter("request", decision("time", "19", false)).await;
        let VoiceEvent::AgentStarted { task_id, .. } = self.t.receive().await else {
            panic!()
        };
        self.t.final_for(task_id).await;
        let id = self.t.delivered(task_id, "Approve?").await;
        Question {
            id,
            work: self.version(),
            expected: ExpectedAnswerType::YesNo,
            expires_at_us: 30_000_000,
        }
    }
    async fn answer(&mut self, q: Question) -> TaskId {
        self.t
            .scripts
            .next
            .lock()
            .push_back(FakeAgent::scripted_only(vec![TimedCognitiveEvent {
                after_ms: 8000,
                event: CognitiveEvent::Failed {
                    message: "lost receipt".into(),
                },
            }]));
        self.act(WorkAction::Answer(q)).await;
        let VoiceEvent::AgentStarted { task_id, .. } = self.t.receive().await else {
            panic!()
        };
        assert_eq!(self.policy.execution(task_id).unwrap().answer, Some(q));
        task_id
    }
}

#[tokio::test(start_paused = true)]
async fn fresh_approval_for_identical_arguments_is_a_distinct_intent() {
    let mut r = Rig::new(false, false);
    let mut ids = Vec::new();
    for _ in 0..2 {
        let q = r.ask().await;
        let id = r.answer(q).await;
        assert!(
            r.policy
                .allow_tool(id, "sender", "change", &json!({"value":1}))
        );
        let op = r.policy.reconcile().unwrap();
        ids.push(op.id);
        *r.host.receipt.lock() = Some(op.id);
        assert_eq!(r.policy.reconcile().unwrap().effect, Effect::Confirmed);
        r.act(WorkAction::Cancel(q.work)).await;
    }
    assert_ne!(ids[0], ids[1]);
    assert_eq!(*r.host.attempts.lock(), ids);
    r.close(4).await;
}

#[tokio::test(start_paused = true)]
async fn wrong_epoch_stale_stop_and_expired_result_cannot_affect_current_delivery() {
    let mut r = Rig::new(false, false);
    let orig = r.t.first().await;
    r.t.send(VoiceEvent::AgentFailed {
        meta: r.t.session.new_meta(),
        task_id: orig.task_id,
        thought_epoch: orig.thought_epoch + 1,
        message: "late".into(),
    })
    .await;
    assert!(
        r.t.session
            .is_task_result_current(orig.task_id, orig.thought_epoch)
    );
    r.t.send(VoiceEvent::AsrPartial {
        meta: r.t.session.new_meta(),
        utterance_id: 1,
        revision: Revision(1),
        hypothesis: "pause".into(),
    })
    .await;
    let key = r.t.session.semantic_snapshot().unwrap().0;
    r.t.returned(&orig).await;
    advance(Duration::from_secs(31)).await;
    r.t.send(VoiceEvent::AsrStreamReset {
        meta: r.t.session.new_meta(),
        generation: 2,
    })
    .await;
    r.t.session.on_control_tick().await.unwrap();
    assert!(r.t.session.retained.is_none());
    assert!(r.t.session.pending_speech.is_empty());
    assert!(r.t.sink.0.lock().is_empty());
    let speech = track(&mut r.t.session, true, None);
    r.t.session.apply_semantic_stop(&key).await.unwrap();
    assert_eq!(r.t.session.state.active_speech_id, Some(speech));
    r.close(1).await;
}

#[tokio::test(start_paused = true)]
async fn protected_speech_defers_only_one_execution_and_shutdown_before_registration_settles_none()
{
    let mut r = Rig::new(false, false);
    let speech = track(&mut r.t.session, true, None);
    r.t.session
        .on_tts_audio_done(speech, r.t.session.state.epochs.speech)
        .await
        .unwrap();
    r.propose(WorkAction::Conversation, SpeechPreference::Unchanged);
    r.t.session
        .commit_managed(
            TurnId::new(),
            "next".into(),
            Revision(1),
            Decision {
                action: WorkAction::Conversation,
                speech: SpeechPreference::Unchanged,
            },
            SemanticFrame::default(),
        )
        .await
        .unwrap();
    assert!(r.t.session.active_tasks.is_empty());
    r.chat.next.lock().push_back(FakeAgent::finalizing("later"));
    r.t.ack(speech).await;
    assert_eq!(r.t.session.active_tasks.len(), 1);
    r.t.ack(speech).await;
    assert_eq!(r.t.session.active_tasks.len(), 1);
    r.close(0).await;
}

#[tokio::test(start_paused = true)]
async fn no_semantic_result_does_not_dispatch_work_and_allows_another_question() {
    let mut r = Rig::new(false, false);
    r.chat
        .next
        .lock()
        .push_back(FakeAgent::finalizing("Please clarify."));
    r.t.send(VoiceEvent::AsrUtteranceFinal {
        meta: r.t.session.new_meta(),
        utterance_id: 3,
        source: AsrSource::Injection,
        transcript: "ambiguous".into(),
    })
    .await;
    advance(Duration::from_millis(1200)).await;
    r.t.session.on_control_tick().await.unwrap();
    let VoiceEvent::AgentStarted { task_id, .. } = r.t.receive().await else {
        panic!()
    };
    r.t.final_for(task_id).await;
    r.t.delivered(task_id, "Please clarify.").await;
    assert!(r.t.scripts.started.lock().is_empty());
    assert!(r.t.session.work_version().is_none());
    r.close(1).await;
}

#[tokio::test(start_paused = true)]
async fn operation_is_bound_before_dispatch_and_a_late_receipt_never_becomes_a_new_result() {
    let mut r = Rig::new(false, false);
    let q = r.ask().await;
    let id = r.answer(q).await;
    let args = json!({"value":1});
    assert!(
        !r.policy
            .allow_tool(id, "sender", "change", &json!({"value":2}))
    );
    assert!(r.policy.allow_tool(id, "sender", "change", &args));
    assert!(!r.policy.allow_tool(id, "sender", "change", &args));
    let op = r.policy.reconcile().unwrap();
    assert_eq!(op.effect, Effect::Unknown);
    assert_eq!(op.work, q.work);
    let latest = r.t.lookup("later", "time", "20", "Updated.", 10000).await;
    assert_ne!(r.version(), op.work);
    assert_eq!(r.policy.reconcile().unwrap().effect, Effect::Unknown);
    assert!(
        !r.policy
            .allow_tool(latest.task_id, "sender", "change", &args)
    );
    *r.host.receipt.lock() = Some(op.id);
    for _ in 0..2 {
        let old = r.policy.reconcile().unwrap();
        assert_eq!(old.effect, Effect::Confirmed);
        assert_eq!(old.task, id);
        assert!(r.t.session.state.active_speech_id.is_none());
        assert!(
            r.t.session
                .is_task_result_current(latest.task_id, latest.thought_epoch)
        );
    }
    assert_eq!(*r.host.attempts.lock(), [op.id]);
    r.close(3).await;
}

#[tokio::test(start_paused = true)]
async fn a_correction_inside_an_answer_cannot_reuse_the_old_approval() {
    let mut r = Rig::new(false, false);
    let q = r.ask().await;
    r.propose(WorkAction::Answer(q), SpeechPreference::Unchanged);
    r.chat
        .next
        .lock()
        .push_back(FakeAgent::finalizing("Clarify?"));
    r.t.utter("yes but change time", decision("time", "20", true))
        .await;
    let VoiceEvent::AgentStarted { task_id, .. } = r.t.receive().await else {
        panic!()
    };
    assert_eq!(
        r.policy.execution(task_id).unwrap().role,
        Role::Conversation
    );
    assert!(
        !r.policy
            .allow_tool(task_id, "sender", "change", &json!({"value":1}))
    );
    r.t.final_for(task_id).await;
    r.t.delivered(task_id, "Clarify?").await;
    r.close(2).await;
}

#[tokio::test(start_paused = true)]
async fn candidate_and_question_expiry_revoke_before_dispatch() {
    for expire in [true, false] {
        let mut r = Rig::new(false, false);
        let q = r.ask().await;
        let id = r.answer(q).await;
        if expire {
            advance(Duration::from_secs(31)).await;
        } else {
            r.t.send(VoiceEvent::AsrPartial {
                meta: r.t.session.new_meta(),
                utterance_id: 1,
                revision: Revision(1),
                hypothesis: "wait".into(),
            })
            .await;
        }
        assert!(
            !r.policy
                .allow_tool(id, "sender", "change", &json!({"value":1}))
        );
        assert!(r.host.attempts.lock().is_empty());
        r.close(2).await;
    }
}

#[tokio::test(start_paused = true)]
async fn stale_question_and_compensation_never_authorize_a_write() {
    let mut r = Rig::new(false, false);
    let q = r.ask().await;
    for action in [
        WorkAction::Conversation,
        WorkAction::Answer(q),
        WorkAction::CancelCommitted,
    ] {
        let id = r.chat(action, "question", "Clarify?").await;
        assert_eq!(r.policy.execution(id).unwrap().role, Role::Conversation);
        assert!(
            !r.policy
                .allow_tool(id, "sender", "change", &json!({"value":1}))
        );
        r.t.delivered(id, "Clarify?").await;
    }
    assert!(r.host.attempts.lock().is_empty());
    r.close(4).await;
}

#[tokio::test(start_paused = true)]
async fn silence_retains_a_result_without_replaying_it_until_requested() {
    let mut r = Rig::new(false, false);
    let first = r.t.first().await;
    r.propose(WorkAction::Wait, SpeechPreference::Silent);
    r.t.utter("listen", stop()).await;
    r.t.returned(&first).await;
    assert!(r.t.session.state.active_speech_id.is_none());
    assert!(r.t.session.audible_ledger.history().is_empty());
    r.propose(WorkAction::Wait, SpeechPreference::Resume);
    r.t.utter("resume", assessment(UserSpeechState::Complete, Some(true)))
        .await;
    let id = r
        .chat(WorkAction::Repeat(r.version()), "repeat", "repeat")
        .await;
    r.t.delivered(id, RESULT).await;
    assert_eq!(r.t.scripts.started.lock().len(), 1);
    r.close(2).await;
}

#[tokio::test(start_paused = true)]
async fn shutdown_during_settlement_quarantines_a_stalled_owner() {
    let mut r = Rig::new(false, false);
    let id = r.chat(WorkAction::Conversation, "hello", "stalled").await;
    r.t.playing(Some(id), "stalled").await;
    let metrics = r.t.session.metrics.clone();
    timeout(Duration::from_secs(6), r.close(1)).await.unwrap();
    assert_eq!(metrics.counter("voice_execution_isolated_total"), 1);
}

#[tokio::test(start_paused = true)]
async fn poisoned_role_does_not_admit_the_next_execution() {
    let mut r = Rig::new(false, false);
    let id = r.chat(WorkAction::Conversation, "hello", "fault").await;
    r.t.delivered(id, "fault").await;
    r.act(WorkAction::Conversation).await;
    assert!(matches!(
        r.t.receive().await,
        VoiceEvent::AgentFailed { .. }
    ));
    assert_eq!(r.chat.started.lock().len(), 1);
    assert_eq!(
        r.t.session
            .metrics
            .counter("voice_execution_isolated_total"),
        1
    );
    r.close(1).await;
}

#[tokio::test(start_paused = true)]
async fn priority_cancel_and_uncertainty_do_not_mean_replacement() {
    let mut r = Rig::new(false, false);
    let orig = r.t.first().await;
    let v = r.version();
    let id = r
        .chat(WorkAction::Delegate, "another request", "Which first?")
        .await;
    assert!(r.policy.execution(id).unwrap().ask_priority);
    r.t.delivered(id, "Which first?").await;
    let id = r
        .chat(WorkAction::Clarify, "maybe change", "What time?")
        .await;
    r.t.delivered(id, "What time?").await;
    assert_eq!(v, r.version());
    assert!(
        r.t.session
            .is_task_result_current(orig.task_id, orig.thought_epoch)
    );
    assert!(r.policy.held());
    r.act(WorkAction::Withdraw(v)).await;
    assert!(!r.policy.held());
    assert!(
        !r.policy
            .allow_tool(orig.task_id, "agent", "change", &json!({"value":1}))
    );
    r.act(WorkAction::Cancel(v)).await;
    assert_eq!(r.t.session.work_version(), None);
    r.t.late(&orig).await;
    r.close(3).await;
}

#[tokio::test(start_paused = true)]
async fn questions_share_the_floor_not_the_slow_execution() {
    let mut r = Rig::new(false, false);
    let orig = r.t.first().await;
    let v = r.version();
    for (at, words, reply) in [(2, FIRST, "네 명입니다."), (5, SECOND, "강남입니다.")] {
        r.t.at(at).await;
        let id = r.chat(WorkAction::Conversation, words, reply).await;
        r.t.delivered(id, reply).await;
        assert!(
            r.t.session
                .is_task_result_current(orig.task_id, orig.thought_epoch)
        );
        assert_eq!(r.version(), v);
    }
    assert!(r.t.zero.elapsed() < Duration::from_secs(10));
    r.t.returned(&orig).await;
    r.t.delivered(orig.task_id, RESULT).await;
    r.t.late(&orig).await;
    assert_eq!(r.t.scripts.started.lock().len(), 1);
    assert_eq!(r.t.session.audible_ledger.history().len(), 3);
    r.close(3).await;
}

#[tokio::test(start_paused = true)]
async fn candidate_holds_without_vad_and_release_does_not_requery() {
    for reset in [true, false] {
        let mut r = Rig::new(false, false);
        let orig = r.t.first().await;
        r.t.at(7).await;
        r.t.send(VoiceEvent::AsrPartial {
            meta: r.t.session.new_meta(),
            utterance_id: 1,
            revision: Revision(1),
            hypothesis: "8시로".into(),
        })
        .await;
        r.t.assess(decision("time", "20", true)).await;
        r.t.returned(&orig).await;
        assert!(!r.t.session.state.local_vad_active);
        assert!(r.t.session.state.active_speech_id.is_none());
        assert_eq!(r.t.session.pending_speech.len(), 1);
        if reset {
            r.t.send(VoiceEvent::AsrStreamReset {
                meta: r.t.session.new_meta(),
                generation: 2,
            })
            .await;
            r.t.session.on_control_tick().await.unwrap();
            r.t.delivered(orig.task_id, RESULT).await;
            r.close(1).await;
        } else {
            r.t.scripts
                .next
                .lock()
                .push_back(FakeAgent::finalizing("Updated."));
            r.t.session.on_control_tick().await.unwrap();
            assert_eq!(r.version().revision, 2);
            assert!(r.t.session.pending_speech.is_empty());
            assert!(r.t.session.retained.is_none());
            let VoiceEvent::AgentStarted { task_id, .. } = r.t.receive().await else {
                panic!()
            };
            r.t.final_for(task_id).await;
            r.t.delivered(task_id, "Updated.").await;
            r.close(2).await;
        }
    }
}

#[tokio::test(start_paused = true)]
async fn identical_unrelated_absent_and_cleared_conditions() {
    for shipment in [false, true] {
        let mut r = Rig::new(false, shipment);
        let (name, value, unrelated) = if shipment {
            ("order", "A1", "destination")
        } else {
            ("time", "19", "name")
        };
        let first = r.t.lookup("lookup", name, value, RESULT, 10000).await;
        let v = r.version();
        r.t.utter("same", decision(name, value, true)).await;
        r.t.utter("unrelated", decision(unrelated, "different", true))
            .await;
        assert_eq!(v, r.version());
        assert!(
            r.t.session
                .is_task_result_current(first.task_id, first.thought_epoch)
        );
        let key = if shipment { "order" } else { "filter" };
        let second = r.t.lookup("changed", key, "B2", "second", 10000).await;
        assert_eq!(
            r.version(),
            WorkVersion {
                id: v.id,
                revision: 2
            }
        );
        assert!(
            !r.t.session
                .is_task_result_current(first.task_id, first.thought_epoch)
        );
        let mut change = decision(key, "C3", true);
        if !shipment {
            change.updates[0].operation = SlotOperation::Clear;
        }
        r.t.scripts
            .next
            .lock()
            .push_back(FakeAgent::finalizing("third"));
        r.t.utter("third", change).await;
        let VoiceEvent::AgentStarted { task_id, .. } = r.t.receive().await else {
            panic!()
        };
        assert_eq!(
            r.version(),
            WorkVersion {
                id: v.id,
                revision: 3
            }
        );
        assert_eq!(
            r.t.session.state.semantic_frame.slot_value(key).is_some(),
            shipment
        );
        r.t.late(&second).await;
        r.t.final_for(task_id).await;
        r.t.delivered(task_id, "third").await;
        r.t.late(&first).await;
        r.close(3).await;
    }
}

#[tokio::test(start_paused = true)]
async fn stop_does_not_seal_a_partial_or_cancel_a_silent_lookup() {
    for progress in [true, false] {
        let mut r = Rig::new(progress, false);
        let first = r.t.first().await;
        if progress {
            r.t.playing(None, PROGRESS).await;
        }
        r.t.at(2).await;
        r.t.send(VoiceEvent::AsrPartial {
            meta: r.t.session.new_meta(),
            utterance_id: 1,
            revision: Revision(1),
            hypothesis: "그만".into(),
        })
        .await;
        r.t.assess(stop()).await;
        assert!(
            r.t.session
                .is_task_result_current(first.task_id, first.thought_epoch)
        );
        assert_eq!(r.t.session.suppressed_audio_watermark, None);
        let words = "그만, 8시로 바꿔줘";
        r.t.send(VoiceEvent::AsrUtteranceFinal {
            meta: r.t.session.new_meta(),
            source: AsrSource::Audio,
            utterance_id: 1,
            transcript: words.into(),
        })
        .await;
        let mut update = decision("time", "20", true);
        update.stop = true;
        advance(Duration::from_millis(300)).await;
        r.t.assess(update).await;
        r.t.scripts
            .next
            .lock()
            .push_back(FakeAgent::finalizing("New."));
        advance(Duration::from_millis(1200)).await;
        r.t.session.on_control_tick().await.unwrap();
        let VoiceEvent::AgentStarted { task_id, .. } = r.t.receive().await else {
            panic!()
        };
        let req = r.t.scripts.last_request();
        assert_eq!(req.input, words);
        assert_eq!(r.version().revision, 2);
        assert_eq!(
            r.t.session.state.semantic_frame.slot_value("time"),
            Some(&json!("20"))
        );
        r.t.final_for(task_id).await;
        r.t.delivered(task_id, "New.").await;
        r.close(2).await;
    }
}

#[tokio::test(start_paused = true)]
async fn interrupted_repeat_does_not_erase_confirmed_delivery() {
    let mut r = Rig::new(false, false);
    let first = r.t.first().await;
    r.t.returned(&first).await;
    r.t.delivered(first.task_id, RESULT).await;
    let repeat = r
        .chat(WorkAction::Repeat(r.version()), "repeat", "repeat")
        .await;
    r.t.playing(Some(repeat), RESULT).await;
    let next = r.chat(WorkAction::Conversation, "status?", "Done.").await;
    let brief = r.chat.last_request().context.brief;
    assert!(brief.contains(r#""result_delivered":true"#));
    assert!(brief.contains(&first.task_id.to_string()));
    r.t.delivered(next, "Done.").await;
    r.close(3).await;
}

#[tokio::test(start_paused = true)]
async fn session_origins_and_timeout_settlement_are_independent() {
    let mut a = Rig::new(false, false);
    let mut b = Rig::new(false, false);
    let orig = a.t.first().await;
    let other = b.t.first().await;
    assert_ne!(a.version(), b.version());
    a.t.late(&other).await;
    b.t.late(&orig).await;
    assert!(
        a.t.session
            .is_task_result_current(orig.task_id, orig.thought_epoch)
    );
    assert!(
        b.t.session
            .is_task_result_current(other.task_id, other.thought_epoch)
    );
    a.close(1).await;
    b.close(1).await;
    let mut r = Rig::new(false, false);
    // Isolate the worker timeout from the fixture's absolute 30-second speech deadline.
    let timeout_ms = 2_000;
    Arc::make_mut(&mut r.t.session.config)
        .agents
        .task
        .timeout_ms = timeout_ms;
    r.chat
        .next
        .lock()
        .push_back(FakeAgent::scripted_only(vec![TimedCognitiveEvent {
            after_ms: timeout_ms + 5000,
            event: CognitiveEvent::Final {
                text: "late".into(),
            },
        }]));
    r.act(WorkAction::Conversation).await;
    assert!(matches!(
        r.t.receive().await,
        VoiceEvent::AgentStarted { .. }
    ));
    advance(Duration::from_millis(timeout_ms + 1)).await;
    assert!(matches!(
        r.t.receive().await,
        VoiceEvent::AgentFailed { .. }
    ));
    let id = r.chat(WorkAction::Conversation, "new", "Ok.").await;
    r.t.delivered(id, "Ok.").await;
    r.close(2).await;
}

#[tokio::test(start_paused = true)]
async fn playback_does_not_own_execution_or_authorize_replay() {
    let mut r = Rig::new(false, false);
    let first = r.t.first().await;
    r.t.returned(&first).await;
    let old = r.t.playing(Some(first.task_id), RESULT).await;
    assert_eq!(r.t.scripts.resolutions.lock().len(), 1);
    let answer = r.chat(WorkAction::Conversation, FIRST, "Four.").await;
    let new = r.t.playing(Some(answer), "Four.").await;
    r.t.ack(old).await;
    assert_eq!(r.t.session.state.active_speech_id, Some(new));
    r.t.ack(new).await;
    let id = r
        .chat(WorkAction::Repeat(r.version()), "again", "repeat")
        .await;
    let repeated = r.t.delivered(id, RESULT).await;
    assert_ne!(old, repeated);
    assert_eq!(
        r.t.session.retained.as_ref().unwrap().task_id,
        first.task_id
    );
    assert_eq!(r.t.scripts.started.lock().len(), 1);
    r.close(3).await;
}

#[tokio::test(start_paused = true)]
async fn completion_during_side_answer_waits_for_its_playback() {
    for during_playback in [false, true] {
        let mut r = Rig::new(false, false);
        let first = r.t.first().await;
        r.t.at(9).await;
        r.propose(WorkAction::Conversation, SpeechPreference::Unchanged);
        r.chat
            .next
            .lock()
            .push_back(FakeAgent::scripted_only(vec![TimedCognitiveEvent {
                after_ms: if during_playback { 0 } else { 800 },
                event: CognitiveEvent::Final {
                    text: "Four.".into(),
                },
            }]));
        r.t.utter(FIRST, assessment(UserSpeechState::Complete, Some(true)))
            .await;
        let VoiceEvent::AgentStarted { task_id, .. } = r.t.receive().await else {
            panic!()
        };
        if !during_playback {
            r.t.returned(&first).await;
            assert!(r.t.session.state.active_speech_id.is_none());
        }
        r.t.final_for(task_id).await;
        let answer = r.t.playing(Some(task_id), "Four.").await;
        if during_playback {
            r.t.returned(&first).await;
        }
        assert_eq!(r.t.session.state.active_speech_id, Some(answer));
        r.t.ack(answer).await;
        r.t.delivered(first.task_id, RESULT).await;
        assert_eq!(r.t.scripts.started.lock().len(), 1);
        r.close(2).await;
    }
}

#[tokio::test(start_paused = true)]
async fn approval_scope_change_is_irreversible_for_old_questions_not_read_results() {
    for text in ["Approve?", RESULT] {
        let mut r = Rig::new(false, false);
        let request = r.t.lookup("lookup", "time", "19", text, 10000).await;
        let version = r.version();
        r.t.utter("change name", decision("name", "Taylor", true))
            .await;
        let mut clear = decision("name", "", true);
        clear.updates[0].operation = SlotOperation::Clear;
        r.t.utter("remove name", clear).await;
        assert_eq!(r.version(), version);
        r.t.returned(&request).await;
        if text == RESULT {
            r.t.delivered(request.task_id, RESULT).await;
        } else {
            assert!(r.t.session.state.active_speech_id.is_none());
            assert!(
                r.t.session
                    .managed
                    .as_ref()
                    .unwrap()
                    .publish_question()
                    .is_none()
            );
            assert_eq!(r.t.session.metrics.counter("voice_claim_rejected_total"), 1);
        }
        assert_eq!(r.t.scripts.started.lock().len(), 1);
        r.close(1).await;
    }
}
