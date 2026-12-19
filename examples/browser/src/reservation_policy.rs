//! Bounded demo policy. The model proposes words and bookings; it never owns authority.

use super::{ReservationRecord, ReservationStore, RestaurantOption};
use anyhow::{Result, ensure};
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;
use uuid::Uuid;
use voice_live::agent::AgentTurnRequest;
use voice_live::clock::ClockRef;
use voice_live::interaction::ExpectedAnswerType;
use voice_live::semantics::{SemanticFrame, SemanticValueStatus};
use voice_live::speech::ClaimClass;
use voice_live::speech::policy::{ReplyEvidence, ReplySource, ReviewedReply, SessionPolicy};
use voice_live::speech::render::{InvocationProof, RenderedReply};
use voice_live::{SessionId, TaskId};

#[derive(Clone, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(super) struct Booking {
    pub restaurant_id: String,
    pub date: String,
    pub time: String,
    pub party_size: u32,
    pub customer_name: String,
    #[serde(default)]
    pub window_seat_requested: bool,
}

impl Booking {
    pub fn matches(&self, record: &ReservationRecord) -> bool {
        self.restaurant_id == record.restaurant_id
            && self.date == record.date
            && self.time == record.time
            && self.party_size == record.party_size
            && self.customer_name == record.customer_name
            && self.window_seat_requested == record.window_seat_requested
    }
}

#[derive(Clone)]
pub(super) struct Permit {
    pub key: (SessionId, Uuid),
    booking: Booking,
    deadline: u64,
    clock: ClockRef,
}

impl Permit {
    pub fn allows(&self, booking: &Booking) -> bool {
        self.clock.now_us() < self.deadline && &self.booking == booking
    }
}

enum Approval {
    Heard(String, Permit),
    Typed(String, Permit),
    Approved(Permit),
}

#[derive(Default)]
struct State {
    active: Option<TaskId>,
    // A proposed challenge is not an input credential. It belongs to the active task until settlement.
    prompt: Option<(String, Permit)>,
    approval: Option<Approval>,
    sender: Option<String>,
    last_attempt: Option<(SessionId, Uuid)>,
    user_words: String,
}

/// Construct one per session; only the backend is shared. No network or model calls occur here.
pub struct ReservationPolicy {
    session: SessionId,
    clock: ClockRef,
    store: Arc<Mutex<ReservationStore>>,
    state: Mutex<State>,
    ko: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Proposal {
    text: String,
    outcome: Option<String>,
    question: Option<ExpectedAnswerType>,
    booking: Option<Booking>,
}

#[derive(Deserialize)]
struct Search {
    date: String,
    time: String,
    party_size: u32,
    options: Vec<RestaurantOption>,
}

impl ReservationPolicy {
    pub fn new(
        session: SessionId,
        clock: ClockRef,
        store: Arc<Mutex<ReservationStore>>,
        language: &str,
    ) -> Self {
        Self {
            session,
            clock,
            store,
            state: Mutex::default(),
            ko: matches!(language, "ko" | "Korean"),
        }
    }

    /// Reconcile a lost response by reading the last attempted operation, never by issuing a new write.
    /// Absence is not proof that an in-flight operation failed.
    pub fn last_reservation(&self) -> Option<ReservationRecord> {
        let key = self.state.lock().last_attempt?;
        self.store.lock().reservations_by_key.get(&key).cloned()
    }

    fn revoke(&self, state: &mut State) {
        if let Some(sender) = state.sender.take() {
            self.store.lock().permits.remove(&sender);
        }
    }

    // Positive composition of non-business expressions, not a blacklist of success words.
    // A different host can validate a larger language without changing the voice runtime.
    fn conversational(&self, text: &str) -> bool {
        let (greetings, requests): (&[&str], &[&str]) = if self.ko {
            (
                &["안녕하세요", "반갑습니다", "감사합니다", "고맙습니다"],
                &[
                    "무엇을 도와드릴까요",
                    "어떻게 도와드릴까요",
                    "예약할 날짜와 시간, 인원을 알려 주세요",
                    "날짜를 알려 주세요",
                    "몇 시가 좋으세요",
                    "몇 명이세요",
                    "어느 식당이 좋으세요",
                    "예약자 성함을 알려 주세요",
                    "다시 말씀해 주시겠어요",
                ],
            )
        } else {
            (
                &[
                    "Hello",
                    "Hello there",
                    "Hi",
                    "Hi there",
                    "Thanks",
                    "Thank you",
                ],
                &[
                    "How can I help",
                    "How may I help you",
                    "Tell me the date, time, and party size for the reservation",
                    "Which date",
                    "What time",
                    "How many people",
                    "Which restaurant",
                    "What name should I use",
                    "Could you repeat that",
                ],
            )
        };
        let stripped = text.strip_suffix(['.', '!', '?']).unwrap_or(text);
        let body = greetings
            .iter()
            .find_map(|prefix| {
                let tail = stripped.strip_prefix(prefix)?;
                tail.strip_prefix("! ").or_else(|| tail.strip_prefix(". "))
            })
            .unwrap_or(stripped);
        if greetings.contains(&stripped) || requests.contains(&body) {
            return true;
        }
        // Allow new combinations of requested fields without accepting a free assertion in a slot.
        let (fields, allowed): (Option<&str>, &[&str]) = if self.ko {
            (
                body.strip_suffix(" 알려 주세요")
                    .or_else(|| body.strip_suffix(" 말씀해 주세요")),
                &["날짜", "시간", "인원", "식당", "성함"],
            )
        } else {
            (
                body.strip_prefix("Could you tell me ")
                    .or_else(|| body.strip_prefix("May I have "))
                    .or_else(|| body.strip_prefix("Please tell me ")),
                &[
                    "the date",
                    "the time",
                    "the party size",
                    "the restaurant",
                    "your name",
                ],
            )
        };
        fields.is_some_and(|list| {
            let mut parts = list.split(if self.ko { ", " } else { " and " });
            parts.next().is_some_and(|word| allowed.contains(&word))
                && parts.next().is_none_or(|word| allowed.contains(&word))
                && parts.next().is_none()
        })
    }

    fn search(&self, proof: &InvocationProof) -> Result<Search> {
        let result: Search = serde_json::from_str(&proof.output)?;
        ensure!(
            proof.operation == "search_availability" && result.party_size > 0,
            "not a search"
        );
        // Dates come from the model. Do not interpolate arbitrary text into a trusted question.
        ensure!(
            result.date.len() == 10
                && result
                    .date
                    .bytes()
                    .enumerate()
                    .all(|(i, b)| if i == 4 || i == 7 {
                        b == b'-'
                    } else {
                        b.is_ascii_digit()
                    }),
            "expected YYYY-MM-DD"
        );
        ensure!(
            result.time.len() == 5
                && result.time.bytes().enumerate().all(|(i, b)| if i == 2 {
                    b == b':'
                } else {
                    b.is_ascii_digit()
                }),
            "expected HH:MM"
        );
        Ok(result)
    }

    fn ask(
        &self,
        state: &mut State,
        booking: Booking,
        search: Search,
        deadline: u64,
    ) -> Result<String> {
        ensure!(
            booking.date == search.date
                && booking.time == search.time
                && booking.party_size == search.party_size,
            "changed lookup"
        );
        let restaurant = search
            .options
            .iter()
            .find(|o| o.id == booking.restaurant_id)
            .ok_or_else(|| anyhow::anyhow!("not a returned option"))?;
        ensure!(
            state.user_words.contains(&booking.customer_name)
                && (1..=48).contains(&booking.customer_name.chars().count())
                && booking.customer_name.trim() == booking.customer_name
                && booking
                    .customer_name
                    .chars()
                    .all(|c| c.is_alphabetic() || c == ' ' || c == '-'),
            "invalid demo name"
        );
        let code = 100_000 + Uuid::new_v4().as_u128() % 900_000;
        let Booking {
            date,
            time,
            party_size,
            customer_name,
            window_seat_requested,
            ..
        } = &booking;
        let name = &restaurant.name;
        let question = if self.ko {
            let seat = if *window_seat_requested {
                "창가 요청"
            } else {
                "창가 요청 없음"
            };
            format!(
                "{name}, {date} {time}, {party_size}명, 예약자 {customer_name}, {seat}, 예약하려면 입력창에 BOOK {code} 입력해 주세요."
            )
        } else {
            let seat = if *window_seat_requested {
                "window requested"
            } else {
                "no window request"
            };
            format!(
                "{name}, {date} at {time}, party of {party_size}, under {customer_name}, {seat}, to book type BOOK {code} in the text box."
            )
        };
        state.prompt = Some((
            format!("BOOK {code}"),
            Permit {
                key: (self.session, Uuid::new_v4()),
                booking,
                deadline,
                clock: self.clock.clone(),
            },
        ));
        Ok(question)
    }
}

impl Drop for ReservationPolicy {
    fn drop(&mut self) {
        if let Some(sender) = self.state.get_mut().sender.take() {
            self.store.lock().permits.remove(&sender);
        }
    }
}

impl ReservationPolicy {
    fn consume_approval(&self, state: &mut State, injected: Option<&str>) {
        self.revoke(state);
        state.approval = match state.approval.take() {
            Some(Approval::Heard(code, permit)) if injected == Some(code.as_str()) => {
                Some(Approval::Typed(code, permit))
            }
            _ => None,
        };
    }
}

impl SessionPolicy for ReservationPolicy {
    fn input(&self, injected: Option<&str>) {
        let mut state = self.state.lock();
        state.prompt = None;
        self.consume_approval(&mut state, injected);
    }

    fn invalidate(&self) {
        let mut state = self.state.lock();
        self.revoke(&mut state);
        state.active = None;
        state.prompt = None;
        state.approval = None;
        state.user_words.clear();
    }

    fn begin(&self, request: &AgentTurnRequest, _: &SemanticFrame) {
        let mut state = self.state.lock();
        self.revoke(&mut state);
        state.active = Some(request.task_id);
        state.prompt = None;
        state.user_words = request.input.chars().take(1024).collect();
        state.approval = match state.approval.take() {
            Some(Approval::Typed(code, permit))
                if code == request.input && self.clock.now_us() < permit.deadline =>
            {
                Some(Approval::Approved(permit))
            }
            _ => None,
        };
    }

    fn allow_tool(&self, task: TaskId, sender: &str, operation: &str, args: &Value) -> bool {
        let mut state = self.state.lock();
        if state.active != Some(task) {
            return false;
        }
        if operation == "search_availability" {
            self.revoke(&mut state);
            state.approval = None;
            return true;
        }
        let Some(Approval::Approved(permit)) = &state.approval else {
            return false;
        };
        if operation != "reserve_restaurant"
            || state.sender.as_ref().is_some_and(|s| s != sender)
            || !serde_json::from_value::<Booking>(args.clone()).is_ok_and(|b| permit.allows(&b))
        {
            return false;
        }
        let key = permit.key;
        let mut store = self.store.lock();
        if store
            .permits
            .get(sender)
            .is_some_and(|existing| existing.key != key)
        {
            return false;
        }
        store.permits.insert(sender.to_owned(), permit.clone());
        state.last_attempt = Some(key);
        state.sender = Some(sender.to_owned());
        true
    }

    fn current(&self, task: TaskId) -> bool {
        self.state.lock().active == Some(task)
    }

    fn settled(&self, task: TaskId, fully_played: bool) {
        let mut state = self.state.lock();
        if state.active != Some(task) {
            return;
        }
        self.revoke(&mut state);
        state.active = None;
        state.user_words.clear();
        state.approval = match state.prompt.take() {
            Some((code, permit)) if fully_played && self.clock.now_us() < permit.deadline => {
                Some(Approval::Heard(code, permit))
            }
            _ => None,
        };
    }

    fn review(&self, evidence: ReplyEvidence<'_>) -> Result<ReviewedReply> {
        let mut state = self.state.lock();
        ensure!(state.active == Some(evidence.task_id), "stale execution");
        self.review_for(&mut state, evidence)
    }
}

impl ReservationPolicy {
    fn review_for(&self, state: &mut State, evidence: ReplyEvidence<'_>) -> Result<ReviewedReply> {
        let raw = evidence.proposal.trim();
        let proposal: Proposal = if raw.starts_with('{') {
            serde_json::from_str(raw)?
        } else {
            Proposal {
                text: raw.into(),
                outcome: None,
                question: None,
                booking: None,
            }
        };
        let outcome = proposal.outcome.as_deref();
        ensure!(
            proposal.booking.is_some() == (outcome == Some("confirmation")),
            "unexpected booking data"
        );
        let mut deadline = self.clock.now_us().saturating_add(120_000_000);
        let reuse = matches!(outcome, Some("repeat_reserved"))
            || (outcome == Some("confirmation") && evidence.current.is_empty());
        let reply = match outcome {
            None => {
                ensure!(
                    evidence.current.is_empty() && self.conversational(&proposal.text),
                    "unverified expression"
                );
                RenderedReply {
                    text: proposal.text,
                    class: ClaimClass::Phatic,
                    question: proposal.question,
                    records: vec![],
                }
            }
            Some("party_size") => {
                ensure!(evidence.current.is_empty(), "unexpected execution");
                let count = evidence
                    .frame
                    .slots
                    .get("party_size")
                    .filter(|v| matches!(v.status, SemanticValueStatus::Committed))
                    .and_then(|v| v.value.as_u64())
                    .filter(|n| (1..=100).contains(n))
                    .ok_or_else(|| anyhow::anyhow!("missing committed count"))?;
                let text = if self.ko {
                    format!("{count}명으로 말씀하셨어요.")
                } else {
                    format!("You said {count} people.")
                };
                RenderedReply {
                    text,
                    class: ClaimClass::Factual,
                    question: None,
                    records: vec![],
                }
            }
            Some(
                kind @ ("availability_checked" | "confirmation" | "reserved" | "repeat_reserved"),
            ) => {
                let proof = if reuse {
                    ensure!(evidence.current.is_empty(), "cannot mix executions");
                    let previous = evidence
                        .previous
                        .ok_or_else(|| anyhow::anyhow!("no prior evidence"))?;
                    ensure!(
                        self.clock.now_us() < previous.expires_at_us,
                        "expired evidence"
                    );
                    deadline = deadline.min(previous.expires_at_us);
                    &previous.proof
                } else {
                    let [proof] = evidence.current else {
                        anyhow::bail!("expected one execution");
                    };
                    proof
                };
                let booking_result = matches!(kind, "reserved" | "repeat_reserved");
                let rule = if booking_result {
                    "reserved"
                } else {
                    "availability_checked"
                };
                ensure!(proof.usable(), "unusable execution");
                let mut question = None;
                let text = if booking_result {
                    ensure!(proof.operation == "reserve_restaurant", "wrong operation");
                    let receipt: ReservationRecord = serde_json::from_str(&proof.output)?;
                    let booking: Booking = serde_json::from_value(proof.arguments.clone())?;
                    ensure!(
                        booking.matches(&receipt) && receipt.status == "committed",
                        "invalid booking receipt"
                    );
                    let store = self.store.lock();
                    let actual = state
                        .last_attempt
                        .and_then(|key| store.reservations_by_key.get(&key));
                    ensure!(
                        actual == Some(&receipt),
                        "receipt does not belong to this session's operation"
                    );
                    let restaurant = store
                        .restaurants
                        .iter()
                        .find(|o| o.id == booking.restaurant_id)
                        .ok_or_else(|| anyhow::anyhow!("unknown restaurant"))?;
                    let name = &restaurant.name;
                    let ReservationRecord {
                        date,
                        time,
                        party_size,
                        confirmation_suffix,
                        ..
                    } = receipt;
                    if self.ko {
                        format!(
                            "{name}, {date} {time}, {party_size}명 예약이 완료됐습니다. 확인 번호 끝자리는 {confirmation_suffix}입니다."
                        )
                    } else {
                        format!(
                            "Booked {name} for {party_size} on {date} at {time}. The confirmation ends in {confirmation_suffix}."
                        )
                    }
                } else {
                    let search = self.search(proof)?;
                    if let Some(booking) = proposal.booking {
                        ensure!(
                            evidence
                                .frame
                                .slot_value("customer_name")
                                .is_none_or(|v| v.as_str() == Some(&booking.customer_name))
                                && evidence
                                    .frame
                                    .slot_value("restaurant_id")
                                    .is_none_or(|v| v.as_str() == Some(&booking.restaurant_id))
                                && evidence
                                    .frame
                                    .slot_value("window_seat_requested")
                                    .is_none_or(
                                        |v| v.as_bool() == Some(booking.window_seat_requested)
                                    ),
                            "booking conflicts with current approval conditions"
                        );
                        deadline = deadline.min(self.clock.now_us().saturating_add(60_000_000));
                        question = Some(ExpectedAnswerType::FreeText);
                        self.ask(state, booking, search, deadline)?
                    } else if search.options.is_empty() {
                        if self.ko {
                            "가능한 곳이 없습니다.".into()
                        } else {
                            "No matching places were found.".into()
                        }
                    } else {
                        let names = search
                            .options
                            .iter()
                            .map(|o| o.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ");
                        if self.ko {
                            format!("{}에 가능한 곳은 {names}입니다.", search.time)
                        } else {
                            format!("Available at {}: {names}.", search.time)
                        }
                    }
                };
                // Validate the actual outgoing expression and the original receipt together, also on replay.
                let canonical = json!({"text":text,"question":question,"outcome":rule}).to_string();
                let checked = evidence
                    .renderer
                    .render(&canonical, std::slice::from_ref(proof))?;
                let expected = if booking_result {
                    ClaimClass::Transactional
                } else {
                    ClaimClass::Factual
                };
                ensure!(
                    checked.class == expected
                        && checked.text == text
                        && checked.records.as_slice() == std::slice::from_ref(&proof.record_id),
                    "unbound result"
                );
                checked
            }
            _ => anyhow::bail!("unknown speech purpose"),
        };
        Ok(ReviewedReply {
            reply,
            expires_at_us: deadline,
            source: if reuse {
                ReplySource::Previous
            } else if outcome == Some("party_size") {
                ReplySource::CommittedSlot("party_size".into())
            } else {
                ReplySource::Current
            },
        })
    }
}

use voice_live::session::work::{
    Conditions, Decision, Effect, Execution, Role, WorkHost, WorkInput, WorkVersion,
};

/// Keep the business permit and receipt with the work role, never the latest conversation turn.
pub struct ReservationWorkHost {
    business: ReservationPolicy,
    lookup: Mutex<Option<Value>>,
    facts: Mutex<Option<(WorkVersion, u64, Value)>>,
}

impl ReservationWorkHost {
    pub fn new(
        session: SessionId,
        clock: ClockRef,
        store: Arc<Mutex<ReservationStore>>,
        language: &str,
    ) -> Self {
        Self {
            business: ReservationPolicy::new(session, clock, store, language),
            lookup: Mutex::default(),
            facts: Mutex::default(),
        }
    }

    fn lookup(get: impl Fn(&str) -> Option<Value>) -> Option<Value> {
        Some(json!({
            "date":get("date")?.as_str()?, "time":get("time")?.as_str()?,
            "party_size":get("party_size")?.as_u64().filter(|n| (1..=100).contains(n))?,
            "area":get("area").unwrap_or(json!("")),
            "parking_required":get("parking_required").unwrap_or(json!(false)),
            "window_seat_preferred":get("window_seat_preferred").unwrap_or(json!(false)),
        }))
    }
}

impl WorkHost for ReservationWorkHost {
    fn decide(&self, input: WorkInput<'_>) -> Decision {
        Decision {
            action: input.proposed_action(),
            speech: Default::default(),
        }
    }

    fn conditions(&self, frame: &SemanticFrame) -> Option<Conditions> {
        Some(Conditions {
            lookup: Self::lookup(|key| frame.slot_value(key).cloned())?,
            approval: json!([
                frame.slot_value("restaurant_id"),
                frame.slot_value("customer_name"),
                frame.slot_value("window_seat_requested")
            ]),
        })
    }

    fn input(&self, injected: Option<&str>) {
        // The work supervisor owns pending delivery and invalidates a question on scope change.
        // Input still revokes every live write permit and consumes the previous heard code.
        let mut state = self.business.state.lock();
        self.business.consume_approval(&mut state, injected);
    }

    fn begin(&self, e: Execution, request: &AgentTurnRequest, frame: &SemanticFrame) {
        if e.role == Role::Work {
            *self.lookup.lock() = self.conditions(frame).map(|terms| terms.lookup);
            self.business.begin(request, frame);
        }
    }

    fn current(&self, e: Execution) -> bool {
        if e.role == Role::Conversation {
            return true;
        }
        let state = self.business.state.lock();
        state.active == Some(e.task)
            && state
                .prompt
                .as_ref()
                .is_none_or(|(_, permit)| self.business.clock.now_us() < permit.deadline)
    }

    fn authorize(&self, e: Execution, sender: &str, tool: &str, args: &Value) -> Option<Uuid> {
        match tool {
            "search_availability" if e.answer.is_none() => {
                let terms = Self::lookup(|key| args.get(key).cloned())?;
                if self.lookup.lock().as_ref() != Some(&terms) {
                    return None;
                }
            }
            "reserve_restaurant" if e.answer.is_some() => (),
            _ => return None,
        }
        if !self.business.allow_tool(e.task, sender, tool, args) {
            return None;
        }
        if tool == "reserve_restaurant" {
            self.business.state.lock().last_attempt.map(|key| key.1)
        } else {
            Some(Uuid::new_v4())
        }
    }

    fn effect(&self, operation: Uuid) -> Effect {
        if self
            .business
            .store
            .lock()
            .reservations_by_key
            .contains_key(&(self.business.session, operation))
        {
            Effect::Confirmed
        } else {
            Effect::Unknown
        }
    }

    fn revoke(&self, task: TaskId) {
        let mut state = self.business.state.lock();
        if state.active == Some(task) {
            self.business.revoke(&mut state);
        }
    }

    fn delivered(&self, e: Execution, full: bool) {
        if e.role == Role::Work {
            self.business.settled(e.task, full);
        }
    }

    fn facts(&self, version: WorkVersion) -> Option<Value> {
        self.facts
            .lock()
            .as_ref()
            .filter(|(v, until, _)| *v == version && self.business.clock.now_us() < *until)
            .map(|(_, _, value)| value.clone())
    }

    fn review(&self, e: Execution, evidence: ReplyEvidence<'_>) -> Result<ReviewedReply> {
        if e.role == Role::Work {
            let reviewed = self.business.review(ReplyEvidence { ..evidence })?;
            if let [p] = evidence.current
                && reviewed.reply.records.contains(&p.record_id)
                && p.usable()
            {
                let value = if p.operation == "search_availability" {
                    let search = self.business.search(p)?;
                    json!({"time":search.time,"date":search.date,"party_size":search.party_size,"options":search.options.iter().take(8).map(|o| (&o.id,&o.name,o.parking)).collect::<Vec<_>>()})
                } else {
                    let receipt: ReservationRecord = serde_json::from_str(&p.output)?;
                    json!({"status":receipt.status,"time":receipt.time,"suffix":receipt.confirmation_suffix})
                };
                *self.facts.lock() =
                    Some((e.version.expect("work"), reviewed.expires_at_us, value));
            }
            return Ok(reviewed);
        }
        // A side answer must not call begin/settled on the still-running lookup.
        let mut state = State {
            last_attempt: self.business.state.lock().last_attempt,
            ..Default::default()
        };
        let proposal: Proposal = serde_json::from_str(evidence.proposal)?;
        ensure!(
            proposal.booking.is_none(),
            "conversation cannot issue a permit"
        );
        ensure!(
            e.ask_priority == (proposal.outcome.as_deref() == Some("priority")),
            "mismatched priority prompt"
        );
        let ko = self.business.ko;
        let (text, class, source) = match proposal.outcome.as_deref() {
            Some("area") => {
                let area = evidence
                    .frame
                    .slot_value("area")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow::anyhow!("missing area"))?;
                ensure!(
                    self.business
                        .store
                        .lock()
                        .restaurants
                        .iter()
                        .any(|o| o.area == area),
                    "unknown area"
                );
                (
                    if ko {
                        format!("{area}이라고 말씀하셨어요.")
                    } else {
                        format!("You said {area}.")
                    },
                    ClaimClass::Factual,
                    ReplySource::CommittedSlot("area".into()),
                )
            }
            Some("priority") => (
                if ko {
                    "어떤 요청을 먼저 처리할까요?"
                } else {
                    "Which request should I handle first?"
                }
                .into(),
                ClaimClass::Phatic,
                ReplySource::Current,
            ),
            _ => return self.business.review_for(&mut state, evidence),
        };
        Ok(ReviewedReply {
            reply: RenderedReply {
                text,
                class,
                question: None,
                records: vec![],
            },
            source,
            expires_at_us: self.business.clock.now_us().saturating_add(30_000_000),
        })
    }
}
