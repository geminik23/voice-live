#[path = "conversation.rs"]
mod conversation;
use super::execution::Lane;
use super::*;
use crate::interaction::TaskState;
use crate::session::work::*;
use conversation::{Dialogue, WorkUpdate};
use tokio::sync::oneshot;

#[derive(Default)]
struct LogicalWork {
    version: Option<WorkVersion>,
    conditions: Option<Conditions>,
    running: Option<TaskId>,
    question: Option<Question>,
    suspended: Option<Question>,
    update: Option<WorkUpdate>,
    held: bool,
    delivered: bool,
    result: Option<TaskId>,
    origin: Option<Execution>,
}

struct Transition {
    action: WorkAction,
    role: Option<Role>,
    retire: Option<TaskId>,
    clear: bool,
    answer: Option<Question>,
}

impl LogicalWork {
    // No clock, model or host calls here. Only the supervisor dispatches the returned commands.
    fn transition(
        &mut self,
        action: WorkAction,
        terms: Option<Conditions>,
        now: u64,
        effect_pending: bool,
    ) -> Transition {
        use WorkAction::*;
        let mut next = Transition {
            action,
            role: None,
            retire: None,
            clear: false,
            answer: None,
        };
        let question = self.question.take();
        if matches!(action, Conversation | Wait | AskPriority | Clarify) {
            self.suspended = question
                .or(self.suspended)
                .filter(|q| q.expires_at_us > now);
        } else {
            self.suspended = None;
        }
        match action {
            Delegate | Revise(_) => {
                if let Some(terms) = terms {
                    self.held = false;
                    if action == Delegate
                        || self
                            .conditions
                            .as_ref()
                            .is_none_or(|old| old.lookup != terms.lookup)
                    {
                        next.retire = self.running;
                        next.clear = true;
                        self.version = Some(match action {
                            Revise(v) => WorkVersion {
                                revision: v.revision + 1,
                                ..v
                            },
                            _ => WorkVersion {
                                id: uuid::Uuid::new_v4(),
                                revision: 1,
                            },
                        });
                        next.role = Some(Role::Work);
                    }
                    self.conditions = Some(terms);
                } else {
                    self.held = true;
                    next.action = Clarify;
                    next.role = Some(Role::Conversation);
                }
            }
            Cancel(_) => {
                next.retire = self.running;
                next.clear = true;
                self.version = None;
                self.conditions = None;
                self.held = false;
            }
            Withdraw(_) => self.held = terms != self.conditions,
            Clarify => {
                self.held = true;
                next.role = Some(Role::Conversation);
            }
            Answer(q)
                if question == Some(q)
                    && q.expires_at_us > now
                    && !self.held
                    && terms == self.conditions
                    && !effect_pending =>
            {
                next.answer = Some(q);
                next.role = Some(Role::Work);
            }
            Wait => (),
            Answer(_) | CancelCommitted | KeepCurrent | SwitchToPending => {
                next.action = Clarify;
                next.role = Some(Role::Conversation);
            }
            Conversation | AskPriority | Repeat(_) => next.role = Some(Role::Conversation),
        }
        next
    }
}

struct Attempt {
    execution: Execution,
    // A changed approval scope stays revoked even if the values later change back.
    approval_stale: bool,
    finish: oneshot::Sender<Option<String>>,
}

// A checked result has no speech identity until it actually gets the floor.
struct PendingResult {
    source: Execution,
    original: String,
    reply: RenderedReply,
    deadline: u64,
}

pub(super) struct Managed {
    pending_result: Option<PendingResult>,
    dialogue: Option<Dialogue>,
    pub policy: Arc<WorkPolicy>,
    worker: Lane,
    conversation: Lane,
    work: LogicalWork,
    foreground: Option<TaskId>,
    repeat: Option<TaskId>,
    attempts: HashMap<TaskId, Attempt>,
    pending_question: Option<Question>,
    preference: SpeechPreference,
    stopped: Option<(SemanticKey, SemanticKey)>,
    deferred: Option<(TurnId, String, Revision, Decision, SemanticFrame)>,
}

impl Managed {
    pub fn validate(
        &self,
        id: crate::SessionId,
        clock: ClockRef,
        config: &VoiceRuntimeConfig,
    ) -> Result<()> {
        anyhow::ensure!(
            !Arc::ptr_eq(&self.worker.agent, &self.conversation.agent),
            "roles require independent agents"
        );
        self.worker.agent.check_binding(Role::Work, &self.policy)?;
        self.conversation
            .agent
            .check_binding(Role::Conversation, &self.policy)?;
        self.policy.bind(id, clock, config)
    }

    pub fn current(&self, id: TaskId, epoch: u64) -> bool {
        self.attempts.get(&id).is_some_and(|a| {
            let e = a.execution;
            e.epoch == epoch
                && match e.role {
                    Role::Work => self.work.running == Some(id) && self.work.version == e.version,
                    Role::Conversation => self.foreground == Some(id),
                }
        })
    }

    pub fn silent(&self) -> bool {
        self.preference == SpeechPreference::Silent
    }

    pub fn holds(&self, id: TaskId) -> bool {
        self.policy.execution(id).is_some_and(|e| {
            e.role == Role::Work
                && (self.foreground.is_some() || self.work.held || self.policy.held())
        })
    }

    pub fn permits_progress(&self) -> bool {
        !self.silent()
            && self.preference != SpeechPreference::ResultsOnly
            && !self.work.held
            && !self.policy.held()
    }

    pub fn note_started(&mut self, id: TaskId) {
        if self.work.running == Some(id) && self.work.update.is_none() {
            self.work.update = Some(WorkUpdate::new(self.attempts[&id].execution));
        }
    }

    pub fn should_defer_result(&self, id: TaskId, turns: &HashMap<TaskId, TurnSpeech>) -> bool {
        self.work.origin.is_some_and(|e| e.task == id)
            && (self.dialogue.is_some()
                || self.foreground.is_some()
                || turns.keys().any(|owner| {
                    self.policy
                        .execution(*owner)
                        .is_some_and(|e| e.role == Role::Conversation)
                }))
    }

    pub fn defer_result(
        &mut self,
        id: TaskId,
        original: String,
        reply: RenderedReply,
        deadline: u64,
    ) {
        let source = self.policy.execution(id).expect("accepted work owner");
        self.discard_pending();
        self.pending_result = Some(PendingResult {
            source,
            original,
            reply,
            deadline,
        });
    }

    fn discard_pending(&mut self) {
        if let Some(result) = self.pending_result.take() {
            self.policy.settled(result.source.task, false);
        }
    }

    pub fn prior_allowed(&self, id: TaskId) -> bool {
        self.repeat == Some(id) && !self.work.held && self.work.result.is_some()
    }

    pub fn conditions_changed(&mut self, frame: &SemanticFrame) {
        if let Some(terms) = &self.work.conditions {
            let next = self.policy.host.conditions(frame);
            if next.as_ref() != Some(terms) {
                let lookup_changed = next.as_ref().is_none_or(|n| n.lookup != terms.lookup);
                self.work.suspended = None;
                self.work.question = None;
                self.policy.hold(true, self.silent());
                if lookup_changed {
                    self.work.held = true;
                }
                if let Some(attempt) = self.work.running.and_then(|id| self.attempts.get_mut(&id)) {
                    attempt.approval_stale = true;
                }
                if self
                    .pending_result
                    .as_ref()
                    .is_some_and(|p| p.reply.question.is_some())
                {
                    self.discard_pending();
                }
                // Invalidate queued and in-flight question admissions without retiring a useful read.
                if self.pending_question.take().is_some()
                    && let Some(id) = self.work.result
                {
                    self.policy.settled(id, false);
                }
            }
        }
    }

    pub fn validate_reply(
        &self,
        id: TaskId,
        reply: &RenderedReply,
        source: &ReplySource,
    ) -> Result<()> {
        let attempt = &self.attempts[&id];
        let e = attempt.execution;
        anyhow::ensure!(
            !attempt.approval_stale || reply.question.is_none(),
            "question belongs to a revoked approval scope"
        );
        if self.repeat == Some(id) {
            anyhow::ensure!(
                self.prior_allowed(id)
                    && *source == ReplySource::Previous
                    && matches!(reply.class, ClaimClass::Factual | ClaimClass::Transactional)
                    && reply.question.is_none(),
                "repeat requires its original observation"
            );
        } else if e.role == Role::Conversation {
            anyhow::ensure!(
                reply.class == ClaimClass::Phatic
                    || matches!(source, ReplySource::CommittedSlot(_)),
                "conversation requires committed or retained evidence"
            );
        } else if reply.class == ClaimClass::Transactional {
            anyhow::ensure!(
                self.policy.reconcile().is_some_and(|op| op.task == id
                    && Some(op.work) == e.version
                    && op.effect == Effect::Confirmed),
                "no confirmed operation"
            );
        }
        Ok(())
    }

    pub fn accept_result(&mut self, id: TaskId, accepted: bool) {
        if !accepted {
            return;
        }
        if self.work.running == Some(id) {
            self.work.origin = Some(self.attempts[&id].execution);
            self.work.delivered = false;
            self.work.result = Some(id);
        } else if self.repeat == Some(id) {
            self.work.result = Some(id);
        }
    }

    pub fn has_deferred(&self) -> bool {
        self.deferred.is_some()
    }
    pub fn publish_question(&self) -> Option<Question> {
        self.work.question
    }

    pub fn release_candidate(&self) {
        let analyzing = self.dialogue.as_ref().is_some_and(|d| d.busy());
        self.policy.hold(self.work.held || analyzing, self.silent());
    }

    pub fn decide(
        &self,
        has_changes: bool,
        assessment: Option<&SemanticAssessment>,
        frame: &SemanticFrame,
        now: u64,
    ) -> Decision {
        let Some(assessment) = assessment.filter(|a| {
            !matches!(
                a.state,
                UserSpeechState::Uncertain
                    | UserSpeechState::Incomplete
                    | UserSpeechState::NoiseOrEcho
                    | UserSpeechState::Backchannel
            )
        }) else {
            return Decision {
                action: WorkAction::Clarify,
                speech: SpeechPreference::Unchanged,
            };
        };
        let question = self
            .work
            .question
            .filter(|q| q.expires_at_us > now && !self.work.held);
        let mut decision = self.policy.host.decide(WorkInput {
            assessment,
            work: self.work.version,
            question,
            frame,
        });
        use WorkAction::*;
        decision.action = match decision.action {
            Delegate
                if self.work.version.is_some()
                    && (self.work.running.is_some()
                        || !self.work.delivered
                        || self.work.question.is_some()
                        || self.work.held) =>
            {
                AskPriority
            }
            Revise(v) | Withdraw(v) | Cancel(v) | Repeat(v) if Some(v) != self.work.version => {
                Clarify
            }
            Answer(q)
                if has_changes
                    || assessment.negated
                    || Some(q) != question
                    || self.work.running.is_some() =>
            {
                Clarify
            }
            other => other,
        };
        decision
    }

    pub fn finish(&mut self, id: TaskId, original: Option<String>) {
        if let Some(attempt) = self.attempts.remove(&id) {
            self.policy.close(id);
            if self.work.running == Some(id) {
                self.work.running = None;
            }
            if self.foreground == Some(id) {
                self.foreground = None;
            }
            if self.repeat == Some(id) {
                self.repeat = None;
            }
            let _ = attempt.finish.send(original);
        }
    }

    pub fn mark_question(
        &mut self,
        id: TaskId,
        speech: SpeechId,
        expected: crate::interaction::ExpectedAnswerType,
        expiry: u64,
    ) {
        if self.work.result == Some(id)
            && let Some(work) = self.work.version
        {
            self.pending_question = Some(Question {
                id: speech,
                work,
                expected,
                expires_at_us: expiry,
            });
        }
    }

    pub fn settle_delivery(&mut self, id: TaskId, full: bool, now: u64) {
        if self.work.result == Some(id) {
            self.work.delivered |= full;
            if let Some(q) = self.pending_question.take()
                && full
                && !self.policy.held()
                && q.expires_at_us > now
                && Some(q.work) == self.work.version
            {
                self.work.question = Some(q);
            }
        }
        if let Some(d) = &mut self.dialogue {
            d.settle_choice(id, full, now);
        }
        self.policy.settled(id, full);
    }
}

impl VoiceSessionBuilder {
    /// Direct composition with isolated agents and a session-local policy. Requires a semantic interaction brain.
    /// Bind work tools to this same policy. Conversation agents must not have tools.
    pub fn for_work(
        config: Arc<VoiceRuntimeConfig>,
        playback: Arc<dyn PlaybackSink>,
        tts: Arc<dyn StreamingTts>,
        task: Arc<dyn WorkAgent>,
        conversation: Arc<dyn WorkAgent>,
        policy: Arc<WorkPolicy>,
    ) -> Self {
        let mut builder = Self::new(config, playback, tts, task.clone());
        builder.managed = Some(Managed {
            pending_result: None,
            dialogue: builder
                .config
                .agents
                .conversation
                .enabled
                .then(Dialogue::default),
            policy,
            worker: Lane::new(task),
            conversation: Lane::new(conversation),
            work: LogicalWork::default(),
            foreground: None,
            repeat: None,
            attempts: HashMap::new(),
            pending_question: None,
            preference: SpeechPreference::default(),
            stopped: None,
            deferred: None,
        });
        builder
    }
}

impl VoiceSession {
    /// The logical identity survives intervening conversation. It is never an execution credential.
    pub fn work_version(&self) -> Option<WorkVersion> {
        self.managed.as_ref()?.work.version
    }

    fn retire_execution(&mut self, id: TaskId) {
        if let Some(mut task) = self.active_tasks.remove(&id) {
            task.cancel();
            self.retire_task_progress(id);
            self.resolve_turn(id, TurnResolution::Discard);
        }
    }

    fn clear_work_result(&mut self) {
        let m = self.managed.as_mut().unwrap();
        m.discard_pending();
        if let Some(id) = m.work.result.take() {
            self.pending_speech
                .retain(|act| self.act_owner.get(&act.id) != Some(&id));
            self.act_owner.retain(|_, owner| *owner != id);
        }
        m.work.delivered = false;
        m.work.origin = None;
        m.work.update = None;
        m.work.suspended = None;
        m.pending_question = None;
        m.work.question = None;
        self.retained = None;
        self.resolve_settled_turns();
    }

    pub(super) fn stop_rebased(&self, original: &SemanticKey, current: &SemanticKey) -> bool {
        self.managed
            .as_ref()
            .and_then(|m| m.stopped.as_ref())
            .is_some_and(|(before, after)| before == original && after == current)
    }

    pub(super) async fn stop_managed(&mut self, key: &SemanticKey) -> Result<()> {
        let origin = (key.generation, key.origin);
        if self.semantic_stop_seen == Some(origin)
            || key.target != self.state.active_speech_id
            || key.speech_epoch != self.state.epochs.speech
        {
            return Ok(());
        }
        self.semantic_stop_seen = Some(origin);
        if let Some(id) = self
            .managed
            .as_ref()
            .filter(|m| m.dialogue.is_none())
            .and_then(|m| m.foreground)
        {
            self.retire_execution(id);
        }
        if key.target.is_some() || !self.pending_speech.is_empty() {
            self.abort_current_speech(InterruptionReason::HardStop)
                .await?;
        }
        // Never consume the transcript here. A longer Final can still carry a correction.
        self.semantic_overlap_pending = false;
        if let Some((after, _, _)) = self.semantic_snapshot() {
            self.managed.as_mut().unwrap().stopped = Some((key.clone(), after));
        }
        Ok(())
    }

    pub(super) async fn commit_managed(
        &mut self,
        turn: TurnId,
        input: String,
        rev: Revision,
        decision: Decision,
        frame: SemanticFrame,
    ) -> Result<()> {
        use WorkAction::*;
        let m = self.managed.as_mut().unwrap();
        if decision.speech != SpeechPreference::Unchanged {
            m.preference = decision.speech;
        }
        if self.current_act_is_never_protected() && decision.speech != SpeechPreference::Silent {
            let m = self.managed.as_mut().unwrap();
            if m.deferred
                .replace((turn, input, rev, decision, frame))
                .is_some()
            {
                self.metrics.inc("voice_turn_deferred_superseded_total");
            }
            return Ok(());
        }
        if self.managed.as_mut().unwrap().deferred.take().is_some() {
            self.metrics.inc("voice_turn_deferred_superseded_total");
        }
        if self.state.active_speech_id.is_some() {
            self.abort_current_speech(if decision.speech == SpeechPreference::Silent {
                InterruptionReason::HardStop
            } else {
                InterruptionReason::UserTurn
            })
            .await?;
        }
        self.settle_all_stopping_now();
        // Drop stale foreground clauses, but keep eligible results owned by the logical work.
        let m = self.managed.as_ref().unwrap();
        self.pending_speech.retain(|act| {
            !m.silent()
                && self.act_owner.get(&act.id).is_none_or(|owner| {
                    Some(*owner) == m.work.result && !matches!(decision.action, Repeat(_))
                })
        });
        self.act_owner
            .retain(|id, _| self.pending_speech.iter().any(|act| act.id == *id));
        self.resolve_settled_turns();
        if let Some(id) = self.managed.as_ref().unwrap().foreground {
            self.retire_execution(id);
        }
        let m = self.managed.as_mut().unwrap();
        let terms = m.policy.host.conditions(&frame);
        let effect_pending = m
            .policy
            .reconcile()
            .is_some_and(|op| op.effect == Effect::Unknown);
        let transition =
            m.work
                .transition(decision.action, terms, self.clock.now_us(), effect_pending);
        m.pending_question = None;
        if matches!(decision.action, Cancel(_)) {
            self.state.active_task_id = None;
            self.state.task = TaskState::Cancelled;
        }
        m.release_candidate();
        if let Some(id) = transition.retire {
            self.retire_execution(id);
        }
        if transition.clear {
            self.clear_work_result();
        }
        if let Some(role) = transition.role {
            self.start_execution(
                (turn, input, rev),
                &frame,
                role,
                transition.answer,
                transition.action,
            );
        } else if let Some(m) = &self.managed
            && let Some(id) = m.work.running
        {
            self.state.active_task_id = Some(id);
        }
        Ok(())
    }

    pub(super) async fn release_managed(&mut self) -> Result<()> {
        if self.current_act_is_never_protected()
            || !self.speech_records.is_empty()
            || self.state.local_vad_active
            || !self.turn_buffer.is_empty()
            || !self.transcript.current_text().is_empty()
        {
            return Ok(());
        }
        if let Some((turn, input, rev, decision, frame)) =
            self.managed.as_mut().and_then(|m| m.deferred.take())
        {
            self.commit_managed(turn, input, rev, decision, frame)
                .await?;
        }
        self.start_next_conversation();
        let m = self.managed.as_mut().unwrap();
        if let Some(pending) = &m.pending_result {
            let source = pending.source;
            if pending.deadline <= self.clock.now_us()
                || source.version != m.work.version
                || m.work.result != Some(source.task)
            {
                m.discard_pending();
                self.metrics.inc("voice_work_delivery_invalidated_total");
            } else if !m.holds(source.task)
                && !m.silent()
                && self.turn_speech.is_empty()
                && self.speech_records.is_empty()
            {
                let result = m.pending_result.take().unwrap();
                self.metrics.inc("voice_work_delivery_attempt_total");
                self.queue_reviewed(
                    source.task,
                    result.original,
                    Ok((result.reply, Some(result.deadline))),
                )
                .await?;
            }
        }
        Ok(())
    }

    fn start_execution(
        &mut self,
        (turn, input, rev): (TurnId, String, Revision),
        frame: &SemanticFrame,
        role: Role,
        answer: Option<Question>,
        action: WorkAction,
    ) {
        let id = TaskId::new();
        let epoch = self.state.epochs.invalidate_thought();
        let heard = self.heard_semantic_context();
        let managed = self.managed.as_ref().unwrap();
        let worker = match role {
            Role::Work => &managed.worker,
            Role::Conversation => &managed.conversation,
        }
        .worker(
            self,
            if role == Role::Conversation && managed.dialogue.is_some() {
                self.config.agents.conversation.timeout_ms
            } else {
                self.config.agents.task.timeout_ms
            },
        );
        let m = self.managed.as_mut().unwrap();
        let version = m.work.version;
        let execution = Execution {
            role,
            turn,
            task: id,
            epoch,
            version,
            answer,
            ask_priority: action == WorkAction::AskPriority,
        };
        match role {
            Role::Work => {
                m.work.running = Some(id);
                m.work.update = None;
                self.state.active_task_id = Some(id);
                self.state.task = TaskState::Reasoning;
            }
            Role::Conversation => {
                m.foreground = Some(id);
                if matches!(action, WorkAction::Repeat(_)) && !m.work.held {
                    m.repeat = Some(id);
                }
            }
        };
        let hints: Vec<_> = self
            .speculative_results
            .iter()
            .map(|r| (r.fingerprint, r.summary.clone()))
            .collect();
        let mut context = if role == Role::Work {
            render_turn_context(
                turn,
                rev,
                frame,
                &hints,
                &self.deep_results,
                &self.config.tts.language,
            )
        } else {
            render_turn_context(turn, rev, frame, &[], &[], &self.config.tts.language)
        };
        let history: Vec<_> = self
            .state
            .committed_user_turns
            .iter()
            .rev()
            .skip_while(|t| t.turn_id != turn)
            .skip(1)
            .take(8)
            .map(|t| t.transcript.chars().take(512).collect::<String>())
            .collect();
        let update = m
            .work
            .update
            .as_ref()
            .filter(|u| u.valid(self.clock.now_us()));
        let facts = version
            .filter(|_| {
                !m.work.held && m.work.origin.is_some() && (update.is_some() || answer.is_some())
            })
            .and_then(|v| m.policy.host.facts(v))
            .filter(|f| f.to_string().len() <= 4096);
        let data = serde_json::json!({
            "work":version.map(|v|(v.id.to_string(),v.revision)),
            "verified_facts":facts,
            "update":update,
            "speech_preference":m.preference,
            "question":m.work.question.filter(|q| q.expires_at_us > self.clock.now_us()).map(|q|(q.id,q.expected)),
            "suspended_question":m.work.suspended.filter(|q| q.expires_at_us > self.clock.now_us()).map(|q|(q.id,q.expected)),
            "priority_request":m.dialogue.as_ref().and_then(|d| d.priority_request(self.clock.now_us())),
            "result_delivered":m.work.delivered,
            "held":m.work.held,
            "ask_priority":execution.ask_priority,
            "needs_clarification":action==WorkAction::Clarify,
            "source_task":m.work.origin.map(|e|e.task.to_string()),
            "source_key":m.work.origin.map(|e|format!("voice-turn-{}",e.turn)),
            "recent_inputs_newest_first":history,
            "heard":heard,
        });
        context.brief.push_str(&format!("\nsession_data: {data}"));
        let request = AgentTurnRequest {
            task_id: id,
            thought_epoch: epoch,
            input,
            context,
            speculative: false,
            dependencies: Vec::new(),
        };
        m.policy.register(execution);
        m.policy.begin(&request, frame);
        let (finish, decision) = oneshot::channel();
        m.attempts.insert(
            id,
            Attempt {
                execution,
                finish,
                approval_stale: false,
            },
        );
        let cancel = CancellationToken::new();

        self.active_tasks.insert(
            id,
            ActiveTask {
                id,
                kind: ActiveTaskKind::MainTurn,
                thought_epoch: epoch,
                dependencies: Vec::new(),
                fingerprint: 0,
                cancellation: cancel.clone(),
                handle: None,
                candidate_generation: self.candidate_generation,
                candidate_utterance_id: None,
            },
        );
        self.workers.spawn(worker.run(request, cancel, decision));
        self.metrics.inc("voice_task_started_total");
    }
}
