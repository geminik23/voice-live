//! Exercise the real session, YAML roles, bound tools, media bridge and ACK path without credentials.
use ai_agents::tools::{Tool, ToolExecutionContext, ToolResult, ToolSafetyMetadata};
use ai_agents_llm::mock::MockLLMProvider;
use browser_example::reservation::{ReservationStore, ReservationWorkHost, task_tools};
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::time::{Duration, Instant, sleep, timeout};
use uuid::Uuid;
use voice_live::agent::AgentTurnRequest;
use voice_live::semantics::SemanticFrame;
use voice_live::session::work::*;
use voice_live::speech::policy::{ReplyEvidence, ReviewedReply};
use voice_live::{
    ClientControlMessage, ClientInput, GatewaySession, RuntimePolicies, ServerMessage, SpeechId,
    VoiceRuntime, VoiceRuntimeConfig,
};

struct DelayedLookup(Arc<dyn Tool>, u64);
#[async_trait::async_trait]
impl Tool for DelayedLookup {
    fn id(&self) -> &str {
        self.0.id()
    }
    fn name(&self) -> &str {
        self.0.name()
    }
    fn description(&self) -> &str {
        self.0.description()
    }
    fn input_schema(&self) -> Value {
        self.0.input_schema()
    }
    fn safety_metadata(&self) -> ToolSafetyMetadata {
        self.0.safety_metadata()
    }
    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        sleep(Duration::from_millis(self.1)).await;
        self.0.execute(args, ctx).await
    }
}

#[derive(Default)]
struct Trace {
    veto_switch: bool,
    calls: Vec<Value>,
    replies: Vec<(voice_live::TaskId, String)>,
    heard: Vec<String>,
}

struct Observe(ReservationWorkHost, Arc<Mutex<Trace>>);
impl WorkHost for Observe {
    fn decide(&self, i: WorkInput<'_>) -> Decision {
        if i.assessment.intent.as_deref() == Some("switch") && self.1.lock().veto_switch {
            return Decision {
                action: WorkAction::Wait,
                speech: SpeechPreference::Unchanged,
            };
        }
        self.0.decide(i)
    }
    fn conditions(&self, f: &SemanticFrame) -> Option<Conditions> {
        self.0.conditions(f)
    }
    fn facts(&self, v: WorkVersion) -> Option<Value> {
        self.0.facts(v)
    }
    fn begin(&self, e: Execution, r: &AgentTurnRequest, f: &SemanticFrame) {
        self.0.begin(e, r, f);
    }
    fn current(&self, e: Execution) -> bool {
        self.0.current(e)
    }
    fn input(&self, text: Option<&str>) {
        self.0.input(text);
    }
    fn revoke(&self, id: voice_live::TaskId) {
        self.0.revoke(id);
    }
    fn effect(&self, id: Uuid) -> Effect {
        self.0.effect(id)
    }
    fn authorize(&self, e: Execution, sender: &str, tool: &str, args: &Value) -> Option<Uuid> {
        let key = self.0.authorize(e, sender, tool, args)?;
        self.1.lock().calls.push(args.clone());
        Some(key)
    }
    fn review(&self, e: Execution, evidence: ReplyEvidence<'_>) -> anyhow::Result<ReviewedReply> {
        let checked = self.0.review(e, evidence)?;
        self.1
            .lock()
            .replies
            .push((e.task, checked.reply.text.clone()));
        Ok(checked)
    }
    fn delivered(&self, e: Execution, full: bool) {
        self.0.delivered(e, full);
        if full {
            let mut trace = self.1.lock();
            let text = trace
                .replies
                .iter()
                .find(|r| r.0 == e.task)
                .unwrap()
                .1
                .clone();
            trace.heard.push(text);
        }
    }
}

fn directory(lang: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("configs")
        .join(lang)
}
fn config(lang: &str) -> VoiceRuntimeConfig {
    VoiceRuntimeConfig::from_file(directory(lang).join("voice-runtime.conversation.yaml")).unwrap()
}
fn search(area: &str, time: &str) -> Value {
    json!({"area":area,"time":time,"party_size":4,"date":"2027-01-02"})
}
fn delegate(area: &str) -> Value {
    let terms = search(area, "19:00");
    let updates: Vec<_> = terms
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| json!({"operation":"set","slot":k,"new_value":v}))
        .collect();
    json!({"assessment":{"state":"complete","intent":"delegate","updates":updates}})
}
fn proposal(intent: &str, reply: Value) -> Value {
    json!({"assessment":{"state":"complete","intent":intent},"reply":reply})
}
fn model(replies: Vec<Value>) -> MockLLMProvider {
    let mut m = MockLLMProvider::new("offline");
    m.set_responses(replies.into_iter().map(|v| v.to_string()).collect(), false);
    m
}
fn lookup(area: &str, time: &str) -> Value {
    json!({"tool":"search_availability","arguments":search(area,time)})
}
fn result() -> Value {
    json!({"text":"Checked.","outcome":"availability_checked"})
}

struct Trial {
    runtime: Arc<VoiceRuntime>,
    session: GatewaySession,
    rx: mpsc::Receiver<ServerMessage>,
    trace: Arc<Mutex<Trace>>,
    chat: MockLLMProvider,
    task: MockLLMProvider,
}
impl Trial {
    async fn new(lang: &str, replies: Vec<Value>, work: Vec<Value>, delay: u64) -> Self {
        let config = config(lang);
        let store =
            ReservationStore::from_yaml_file(&directory(lang).join("restaurants.yaml")).unwrap();
        let chat = model(replies);
        let task = model(work);
        let trace = Arc::new(Mutex::new(Trace::default()));
        let (c, t, log) = (chat.clone(), task.clone(), trace.clone());
        let language = config.tts.language.clone();
        let mut tools = task_tools(store.clone());
        tools[0] = Arc::new(DelayedLookup(tools[0].clone(), delay));
        let policies = RuntimePolicies::default()
            .with_task_tools(tools)
            .with_work_host(move |id, clock| {
                Arc::new(Observe(
                    ReservationWorkHost::new(id, clock, store.clone(), &language),
                    log.clone(),
                ))
            })
            .with_role_models(move |role| match role {
                Role::Conversation => Arc::new(c.clone()),
                Role::Work => Arc::new(t.clone()),
            });
        let runtime = VoiceRuntime::build_with_policies(config, None, policies)
            .await
            .unwrap();
        let (tx, rx) = mpsc::channel(256);
        let session = runtime.create_session(tx).await.unwrap();
        session
            .input_tx
            .send(ClientInput::Control(ClientControlMessage::SessionStart {
                input_sample_rate: 16000,
                channels: 1,
            }))
            .await
            .unwrap();
        Self {
            runtime,
            session,
            rx,
            trace,
            chat,
            task,
        }
    }
    fn say(&self, text: &str) {
        assert!(self.runtime.inject_user_text(self.session.session_id, text));
    }
    async fn play(&mut self) -> SpeechId {
        let mut start = None;
        let mut pcm = false;
        let id = timeout(Duration::from_secs(20), async {
            loop {
                match self.rx.recv().await.unwrap() {
                    ServerMessage::Json(v) if v["type"] == "speech_started" => {
                        start = Some((
                            serde_json::from_value::<SpeechId>(v["speech_id"].clone()).unwrap(),
                            v["speech_epoch"].as_u64().unwrap(),
                        ));
                    }
                    ServerMessage::Binary(_) => pcm = true,
                    ServerMessage::Json(v) if v["type"] == "speech_done" => {
                        let (speech_id, speech_epoch) = start.unwrap();
                        assert_eq!(v["speech_id"], json!(speech_id));
                        assert!(pcm);
                        self.session
                            .input_tx
                            .send(ClientInput::Control(
                                ClientControlMessage::PlaybackCompleted {
                                    speech_id,
                                    speech_epoch,
                                },
                            ))
                            .await
                            .unwrap();
                        break speech_id;
                    }
                    _ => (),
                }
            }
        })
        .await
        .expect("missing authorized playback");
        sleep(Duration::from_millis(60)).await;
        id
    }
    async fn close(self) {
        self.runtime.close_session(self.session.session_id).await;
    }
}

#[tokio::test(start_paused = true)]
async fn slow_work_and_two_side_answers_through_configured_roles() {
    for (lang, area, place, count) in [
        ("en", "Downtown", "Harbor Table", "4 people"),
        ("ko", "강남", "강남 테이블", "4명"),
    ] {
        let mut t = Trial::new(
            lang,
            vec![
                delegate(area),
                proposal("conversation", json!({"text":"","outcome":"party_size"})),
                proposal("conversation", json!({"text":"","outcome":"area"})),
            ],
            vec![lookup(area, "19:00"), result()],
            10000,
        )
        .await;
        t.say(if lang == "ko" {
            "1월 2일 저녁 7시 강남 네 명 자리 찾아줘"
        } else {
            "Table for four Downtown at 19:00 on 2027-01-02"
        });
        timeout(Duration::from_secs(3), async {
            while t.trace.lock().calls.is_empty() {
                sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(t.task.call_count(), 1);
        let started = Instant::now();
        sleep(Duration::from_secs(2)).await;
        t.say(if lang == "ko" {
            "몇 명이었지?"
        } else {
            "How many?"
        });
        t.play().await;
        tokio::time::sleep_until(started + Duration::from_secs(5)).await;
        t.say(if lang == "ko" {
            "강남이라고 했지?"
        } else {
            "Where?"
        });
        t.play().await;
        assert!(started.elapsed() < Duration::from_secs(8));
        assert_eq!(t.trace.lock().heard.len(), 2);
        t.play().await;
        assert_eq!(t.chat.call_count(), 3);
        assert_eq!(t.task.call_count(), 2);
        {
            let log = t.trace.lock();
            assert_eq!(log.calls, vec![search(area, "19:00")]);
            assert_eq!(log.heard.len(), 3);
            assert!(log.heard[0].contains(count));
            assert!(log.heard[1].contains(area));
            assert!(log.heard[2].contains(place));
        }
        assert_eq!(
            t.runtime.metrics().counter("voice_execution_settled_total"),
            4
        );
        t.close().await;
    }
}

#[tokio::test(start_paused = true)]
async fn combined_answer_and_revision_replaces_only_the_lookup() {
    let change = json!({"assessment":{"state":"correction","intent":"revise","stop":true,"updates":[{"slot":"time","operation":"replace","new_value":"20:00"}]},"revision":1,"reply":{"text":"","outcome":"party_size"}});
    let mut t = Trial::new(
        "en",
        vec![delegate("Downtown"), change],
        vec![
            lookup("Downtown", "19:00"),
            lookup("Downtown", "20:00"),
            result(),
        ],
        4500,
    )
    .await;
    t.say("Find four seats Downtown at 19:00");
    sleep(Duration::from_secs(2)).await;
    t.say("Stop explaining. How many was it? Change to 20:00.");
    t.play().await;
    t.play().await;
    assert_eq!(
        t.trace.lock().calls,
        vec![search("Downtown", "19:00"), search("Downtown", "20:00")]
    );
    assert_eq!(
        t.trace.lock().heard,
        ["You said 4 people.", "Available at 20:00: Harbor Table."]
    );
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn silence_holds_completion_until_resume_without_repeat() {
    let preference =
        |p: &str| json!({"assessment":{"state":"complete","intent":"wait"},"speech":p});
    let mut t = Trial::new(
        "en",
        vec![
            delegate("Downtown"),
            preference("silent"),
            preference("resume"),
        ],
        vec![lookup("Downtown", "19:00"), result()],
        3000,
    )
    .await;
    t.say("Find four seats");
    sleep(Duration::from_secs(2)).await;
    t.say("Don't speak yet");
    sleep(Duration::from_secs(4)).await;
    assert_eq!(t.trace.lock().replies.len(), 1);
    assert!(t.rx.try_recv().is_err());
    t.say("You can talk now");
    t.play().await;
    assert_eq!(t.trace.lock().heard, ["Available at 19:00: Harbor Table."]);
    assert_eq!(t.trace.lock().calls.len(), 1);
    assert_eq!(t.task.call_count(), 2);
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn conversation_rejects_unproven_claims_without_silencing_new_questions() {
    let mut t = Trial::new(
        "en",
        vec![
            proposal("conversation", json!("Booked!")),
            proposal("conversation", json!({"text":"Booked!","outcome":null})),
            proposal(
                "conversation",
                json!({"text":"Booked!","outcome":"reserved"}),
            ),
            proposal(
                "conversation",
                json!({"text":"Could you tell me the date and your name?"}),
            ),
        ],
        vec![],
        0,
    )
    .await;
    for _ in 0..4 {
        t.say("Hello");
        t.play().await;
    }
    assert_eq!(t.runtime.metrics().counter("voice_claim_rejected_total"), 3);
    assert_eq!(
        t.trace.lock().heard,
        ["Could you tell me the date and your name?"]
    );
    assert_eq!(t.task.call_count(), 0);
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn typed_approval_after_full_question_commits_once_and_replays_without_tools() {
    let booking = json!({"restaurant_id":"harbor-table","date":"2027-01-02","time":"19:00","party_size":4,"customer_name":"Taylor","window_seat_requested":false});
    let mut t = Trial::new(
        "en",
        vec![delegate("Downtown")],
        vec![
            lookup("Downtown", "19:00"),
            json!({"text":"","outcome":"confirmation","booking":booking}),
            json!({"tool":"reserve_restaurant","arguments":booking}),
            json!({"text":"","outcome":"reserved"}),
        ],
        0,
    )
    .await;
    t.say("Book Harbor Table Downtown on Jan 2 at 7 pm for four under Taylor");
    let question = t.play().await;
    let prompt = t.trace.lock().heard[0].clone();
    let code = prompt
        .split_once("BOOK ")
        .unwrap()
        .1
        .split_whitespace()
        .next()
        .unwrap();
    t.chat.set_responses(vec![json!({"assessment":{"state":"answer","intent":"answer"},"revision":1,"question":question}).to_string(),json!({"assessment":{"state":"complete","intent":"repeat"},"revision":1,"reply":{"text":"","outcome":"repeat_reserved"}}).to_string()],false);
    t.say(&format!("BOOK {code}"));
    let a = t.play().await;
    t.play().await;
    t.say("Repeat");
    assert_ne!(t.play().await, a);
    t.play().await;
    {
        let log = t.trace.lock();
        assert_eq!(log.calls.len(), 2);
        assert_eq!(log.calls[1], booking);
        assert_eq!(log.heard.len(), 3);
        assert!(log.heard[1].contains("Booked Harbor Table"));
        assert_eq!(log.heard[1], log.heard[2]);
    }
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn queued_commits_keep_both_transcripts_and_use_one_conversation_lane() {
    let mut t = Trial::new(
        "en",
        vec![
            proposal("conversation", json!({"text":"Hello!"})),
            proposal("conversation", json!({"text":"Thanks!"})),
        ],
        vec![],
        0,
    )
    .await;
    t.chat.set_latency(2200);
    t.say("First");
    sleep(Duration::from_millis(1500)).await;
    t.say("Second");
    t.play().await;
    t.play().await;
    let calls = t.chat.call_history();
    assert_eq!(calls.len(), 2);
    for (call, expected) in calls.iter().zip(["First", "Second"]) {
        assert_eq!(
            call.messages
                .iter()
                .rev()
                .find(|m| matches!(m.role, ai_agents::llm::Role::User))
                .unwrap()
                .content,
            expected
        );
    }
    assert_eq!(t.trace.lock().heard, ["Hello!", "Thanks!"]);
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn switching_requires_a_played_choice_and_keeps_original_request_text() {
    let mut second = delegate("Midtown");
    second["reply"] = json!({"text":"","outcome":"priority"});
    let switch = json!({"assessment":{"state":"complete","intent":"switch"},"revision":1});
    let mut t = Trial::new(
        "en",
        vec![delegate("Downtown"), second, switch],
        vec![
            lookup("Downtown", "19:00"),
            lookup("Midtown", "19:00"),
            result(),
        ],
        6500,
    )
    .await;
    t.say("First request");
    sleep(Duration::from_secs(2)).await;
    t.say("Independent second request");
    t.play().await;
    assert_eq!(t.trace.lock().calls.len(), 1);
    t.say("The second one instead");
    t.play().await;
    assert_eq!(
        t.trace.lock().calls,
        vec![search("Downtown", "19:00"), search("Midtown", "19:00")]
    );
    assert_eq!(
        t.trace.lock().heard,
        [
            "Which request should I handle first?",
            "Available at 19:00: Garden Kitchen."
        ]
    );
    assert!(
        t.task.call_history()[1]
            .messages
            .iter()
            .any(|m| m.content == "Independent second request")
    );
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn side_question_keeps_context_but_cannot_approve_a_booking() {
    let booking = json!({"restaurant_id":"harbor-table","date":"2027-01-02","time":"19:00","party_size":4,"customer_name":"Taylor"});
    let mut t = Trial::new(
        "en",
        vec![
            delegate("Downtown"),
            proposal("conversation", json!({"text":"","outcome":"party_size"})),
        ],
        vec![
            lookup("Downtown", "19:00"),
            json!({"text":"","outcome":"confirmation","booking":booking}),
        ],
        0,
    )
    .await;
    t.say("Book Harbor Table for four under Taylor");
    let q = t.play().await;
    t.say("How many?");
    t.play().await;
    t.chat.set_response(
        json!({"assessment":{"state":"answer","intent":"answer"},"revision":1,"question":q})
            .to_string(),
    );
    t.say("Yes");
    t.play().await;
    let call = t.chat.last_call().unwrap();
    let ctx = call
        .messages
        .iter()
        .find(|m| matches!(m.role, ai_agents::llm::Role::System))
        .unwrap();
    assert!(
        ctx.content
            .contains(&format!("\"suspended_question\":[\"{q}\""))
    );
    assert_eq!(t.trace.lock().calls.len(), 1);
    assert_eq!(t.task.call_count(), 2);
    assert_eq!(t.runtime.metrics().counter("voice_claim_rejected_total"), 1);
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn missing_host_overrides_and_tool_bearing_conversation_are_errors() {
    let c = config("en");
    assert!(
        VoiceRuntime::build_with_policies(c.clone(), None, RuntimePolicies::default())
            .await
            .is_err()
    );
    let mut conflict = c.clone();
    conflict.agents.interaction.enabled = true;
    assert!(VoiceRuntime::build(conflict).await.is_err());
    let mut wrong = c;
    std::mem::swap(
        &mut wrong.agents.conversation.spec,
        &mut wrong.agents.task.spec,
    );
    let store =
        ReservationStore::from_yaml_file(&directory("en").join("restaurants.yaml")).unwrap();
    let policies = RuntimePolicies::default()
        .with_work_host(move |id, clock| {
            Arc::new(ReservationWorkHost::new(
                id,
                clock,
                store.clone(),
                "English",
            ))
        })
        .with_role_models(|_| Arc::new(model(vec![])));
    let rt = VoiceRuntime::build_with_policies(wrong, None, policies)
        .await
        .unwrap();
    assert!(rt.create_session(mpsc::channel(1).0).await.is_err());
    assert_eq!(rt.session_count(), 0);
}

#[tokio::test(start_paused = true)]
async fn simultaneous_sessions_do_not_share_turns_or_permission() {
    let config = config("en");
    let store =
        ReservationStore::from_yaml_file(&directory("en").join("restaurants.yaml")).unwrap();
    let chats = Arc::new(Mutex::new(Vec::new()));
    let log = chats.clone();
    let policies = RuntimePolicies::default()
        .with_task_tools(task_tools(store.clone()))
        .with_work_host(move |id, clock| {
            Arc::new(ReservationWorkHost::new(
                id,
                clock,
                store.clone(),
                "English",
            ))
        })
        .with_role_models(move |role| {
            let mock = model(vec![proposal("conversation", json!({"text":"Hello!"}))]);
            if role == Role::Conversation {
                log.lock().push(mock.clone());
            }
            Arc::new(mock)
        });
    let runtime = VoiceRuntime::build_with_policies(config, None, policies)
        .await
        .unwrap();
    let (a, _rx_a) = mpsc::channel(32);
    let (b, _rx_b) = mpsc::channel(32);
    let a = runtime.create_session(a).await.unwrap();
    let b = runtime.create_session(b).await.unwrap();
    for (s, text) in [(&a, "only-alpha"), (&b, "only-beta")] {
        s.input_tx
            .send(ClientInput::Control(ClientControlMessage::SessionStart {
                input_sample_rate: 16000,
                channels: 1,
            }))
            .await
            .unwrap();
        assert!(runtime.inject_user_text(s.session_id, text));
    }
    sleep(Duration::from_secs(2)).await;
    assert_eq!(chats.lock().len(), 2);
    for (i, own, other) in [
        (0, "only-alpha", "only-beta"),
        (1, "only-beta", "only-alpha"),
    ] {
        let call = chats.lock()[i].last_call().unwrap();
        assert!(call.messages.iter().any(|m| m.content == own));
        assert!(call.messages.iter().all(|m| !m.content.contains(other)));
    }
    runtime.close_session(a.session_id).await;
    runtime.close_session(b.session_id).await;
    assert_eq!(runtime.session_count(), 0);
}

#[tokio::test(start_paused = true)]
async fn task_claim_without_a_receipt_cannot_reach_playback_as_a_result() {
    for invalid in [
        json!({"text":"Booked!"}),
        json!({"text":"Booked!","outcome":null}),
        json!({"text":"Booked!","outcome":"reserved"}),
    ] {
        let mut t = Trial::new("en", vec![delegate("Downtown")], vec![invalid], 0).await;
        t.say("Find a table");
        t.play().await;
        assert!(t.trace.lock().calls.is_empty());
        assert!(t.trace.lock().heard.is_empty());
        assert_eq!(t.runtime.metrics().counter("voice_claim_rejected_total"), 1);
        t.close().await;
    }
}

#[tokio::test(start_paused = true)]
async fn old_revision_cannot_replace_work_and_withdrawal_releases_the_result() {
    let invalid = json!({"assessment":{"state":"correction","intent":"revise","updates":[{"slot":"time","operation":"replace","new_value":"20:00"}]},"revision":7});
    let withdraw = json!({"assessment":{"state":"complete","intent":"withdraw"},"revision":1});
    let mut t = Trial::new(
        "en",
        vec![delegate("Downtown"), invalid, withdraw],
        vec![lookup("Downtown", "19:00"), result()],
        3000,
    )
    .await;
    t.say("Search");
    sleep(Duration::from_secs(2)).await;
    t.say("Correction");
    t.play().await;
    sleep(Duration::from_secs(2)).await;
    assert!(t.rx.try_recv().is_err());
    assert_eq!(t.trace.lock().replies.len(), 1);
    t.say("Ignore that change");
    t.play().await;
    assert_eq!(t.trace.lock().heard, ["Available at 19:00: Harbor Table."]);
    assert_eq!(t.trace.lock().calls.len(), 1);
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn conversation_timeout_releases_the_lane_without_dispatching_work() {
    let mut t = Trial::new(
        "en",
        vec![proposal("conversation", json!({"text":"Hello!"}))],
        vec![],
        0,
    )
    .await;
    t.chat.set_latency(6000);
    t.say("First");
    t.play().await;
    assert_eq!(t.runtime.metrics().counter("voice_agent_failed_total"), 1);
    t.chat.set_latency(0);
    t.say("Second");
    t.play().await;
    assert_eq!(t.trace.lock().heard, ["Hello!"]);
    assert_eq!(t.task.call_count(), 0);
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn a_parking_question_does_not_add_a_filter_but_a_revision_does() {
    let filter = json!({"assessment":{"state":"correction","intent":"revise","updates":[{"slot":"parking_required","operation":"set","new_value":true}]},"revision":1});
    let mut filtered = lookup("Midtown", "19:00");
    filtered["arguments"]["parking_required"] = json!(true);
    let mut t = Trial::new(
        "en",
        vec![
            delegate("Midtown"),
            proposal("conversation", json!({"text":"Which restaurant?"})),
            filter,
        ],
        vec![lookup("Midtown", "19:00"), filtered, result()],
        5000,
    )
    .await;
    t.say("Table in Midtown");
    sleep(Duration::from_secs(2)).await;
    t.say("Is there parking?");
    t.play().await;
    assert_eq!(t.trace.lock().calls.len(), 1);
    t.say("Only places with parking");
    t.play().await;
    let calls = t.trace.lock().calls.clone();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[1]["parking_required"], true);
    assert_eq!(
        t.trace.lock().heard,
        ["Which restaurant?", "No matching places were found."]
    );
    t.close().await;
}

fn preference(value: &str) -> Value {
    json!({"assessment":{"state":"complete","intent":"wait"},"speech":value})
}

fn booking_script() -> Vec<Value> {
    let booking = json!({"restaurant_id":"harbor-table","date":"2027-01-02","time":"19:00","party_size":4,"customer_name":"Taylor","window_seat_requested":false});
    vec![
        lookup("Downtown", "19:00"),
        json!({"text":"","outcome":"confirmation","booking":booking}),
        json!({"tool":"reserve_restaurant","arguments":booking}),
        json!({"text":"","outcome":"reserved"}),
    ]
}

async fn enter_code(t: &mut Trial, speech: &str) {
    let question = t.play().await;
    let prompt = t.trace.lock().heard.last().unwrap().clone();
    let code = prompt
        .split_once("BOOK ")
        .unwrap()
        .1
        .split_whitespace()
        .next()
        .unwrap();
    t.chat.set_response(json!({"assessment":{"state":"answer","intent":"answer"},"revision":1,"question":question,"speech":speech}).to_string());
    t.say(&format!("BOOK {code}"));
    sleep(Duration::from_secs(2)).await;
}

#[tokio::test(start_paused = true)]
async fn merge_guard_changed_approval_rejects_late_and_waiting_questions() {
    for delay in [3000, 6500] {
        let change = json!({"assessment":{"state":"correction","intent":"revise","updates":[{"slot":"customer_name","operation":"replace","new_value":"Jordan"}]},"revision":1});
        let mut t = Trial::new(
            "en",
            vec![
                delegate("Downtown"),
                preference("silent"),
                change,
                preference("resume"),
            ],
            booking_script(),
            delay,
        )
        .await;
        t.say("Book Harbor Table for four under Taylor");
        sleep(Duration::from_millis(1600)).await;
        t.say("Wait before speaking");
        sleep(Duration::from_secs(3)).await;
        t.say("Change the name to Jordan");
        sleep(Duration::from_secs(4)).await;
        t.say("Resume");
        sleep(Duration::from_secs(2)).await;
        assert_eq!(t.task.call_count(), 2);
        assert_eq!(t.trace.lock().calls.len(), 1);
        assert!(
            t.rx.try_recv().is_err(),
            "obsolete question queued after delay {delay}"
        );
        t.close().await;
    }
}

#[tokio::test(start_paused = true)]
async fn merge_guard_deferred_question_is_usable_only_after_playback() {
    let mut t = Trial::new(
        "en",
        vec![
            delegate("Downtown"),
            preference("silent"),
            preference("resume"),
        ],
        booking_script(),
        3000,
    )
    .await;
    t.say("Book Harbor Table for four under Taylor");
    sleep(Duration::from_secs(2)).await;
    t.say("Wait before speaking");
    sleep(Duration::from_secs(4)).await;
    assert!(t.rx.try_recv().is_err());
    assert_eq!(t.trace.lock().replies.len(), 1);
    t.say("Resume");
    enter_code(&mut t, "unchanged").await;
    assert_eq!(t.trace.lock().calls.len(), 2);
    t.play().await;
    t.play().await;
    assert!(t.trace.lock().heard[1].contains("Booked Harbor Table"));
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn merge_guard_silent_repeat_does_not_consume_unheard_receipt() {
    let mut t = Trial::new("en", vec![delegate("Downtown")], booking_script(), 0).await;
    t.say("Book Harbor Table for four under Taylor");
    enter_code(&mut t, "silent").await;
    assert_eq!(t.trace.lock().calls.len(), 2);
    assert_eq!(t.trace.lock().replies.len(), 2);
    t.chat.set_responses(vec![json!({"assessment":{"state":"complete","intent":"repeat"},"revision":1,"reply":{"text":"","outcome":"repeat_reserved"}}).to_string(),preference("resume").to_string()],false);
    t.say("Repeat the result");
    sleep(Duration::from_secs(2)).await;
    assert!(t.rx.try_recv().is_err());
    t.say("Resume");
    t.play().await;
    t.play().await;
    assert_eq!(t.trace.lock().heard.len(), 2);
    assert!(t.trace.lock().heard[1].contains("Booked Harbor Table"));
    assert_eq!(t.trace.lock().calls.len(), 2);
    assert!(t.rx.try_recv().is_err());
    t.close().await;
}

async fn priority_trial(decisions: Vec<Value>) -> Trial {
    let mut second = delegate("Midtown");
    second["reply"] = json!({"text":"","outcome":"priority"});
    let mut chat = vec![delegate("Downtown"), second];
    chat.extend(decisions);
    let mut t = Trial::new(
        "en",
        chat,
        vec![
            lookup("Downtown", "19:00"),
            lookup("Midtown", "19:00"),
            result(),
        ],
        10000,
    )
    .await;
    t.say("Search Downtown");
    sleep(Duration::from_secs(2)).await;
    t.say("Also search Midtown");
    t.play().await;
    t
}

fn switch() -> Value {
    json!({"assessment":{"state":"complete","intent":"switch"},"revision":1})
}

#[tokio::test(start_paused = true)]
async fn merge_guard_invalid_choice_preserves_prompt_and_speech() {
    let mut invalid = switch();
    invalid["assessment"]["negated"] = json!(true);
    invalid["speech"] = json!("silent");
    let t = priority_trial(vec![invalid, switch()]).await;
    t.say("Unclear");
    sleep(Duration::from_secs(2)).await;
    assert_eq!(t.runtime.metrics().counter("voice_claim_rejected_total"), 1);
    t.say("Switch to Midtown");
    sleep(Duration::from_secs(2)).await;
    let call = t.chat.last_call().unwrap();
    let system = &call
        .messages
        .iter()
        .find(|m| matches!(m.role, ai_agents::llm::Role::System))
        .unwrap()
        .content;
    assert!(system.contains(r#""speech_preference":"unchanged""#));
    assert!(system.contains(r#""priority_request":"Also search Midtown""#));
    assert_eq!(t.trace.lock().calls.len(), 2);
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn merge_guard_host_wait_cannot_become_a_switch() {
    let t = priority_trial(vec![switch(), switch()]).await;
    t.trace.lock().veto_switch = true;
    t.say("Switch");
    sleep(Duration::from_secs(2)).await;
    assert_eq!(t.trace.lock().calls.len(), 1);
    t.trace.lock().veto_switch = false;
    t.say("Switch now");
    sleep(Duration::from_secs(2)).await;
    assert_eq!(t.trace.lock().calls[1], search("Midtown", "19:00"));
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn merge_guard_rejected_reply_cannot_launch_a_replacement() {
    let invalid = json!({"assessment":{"state":"correction","intent":"revise","updates":[{"slot":"time","operation":"set","new_value":"20:00"}]},"revision":1,"reply":{"text":"Booked!"}});
    let mut t = Trial::new(
        "en",
        vec![delegate("Downtown"), invalid],
        vec![
            lookup("Downtown", "19:00"),
            lookup("Downtown", "20:00"),
            result(),
        ],
        5000,
    )
    .await;
    t.say("Search Downtown");
    sleep(Duration::from_secs(2)).await;
    t.say("Change time");
    t.play().await;
    assert_eq!(t.runtime.metrics().counter("voice_claim_rejected_total"), 1);
    assert_eq!(t.trace.lock().calls, vec![search("Downtown", "19:00")]);
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn merge_guard_rejected_choice_then_keep_releases_original() {
    let mut invalid = switch();
    invalid["assessment"]["negated"] = json!(true);
    let keep = json!({"assessment":{"state":"complete","intent":"keep"},"revision":1});
    let mut t = priority_trial(vec![invalid, keep]).await;
    t.task.set_response(result().to_string());
    t.say("Not that one");
    t.play().await;
    t.say("Keep the first");
    t.play().await;
    assert_eq!(
        t.trace.lock().heard,
        [
            "Which request should I handle first?",
            "Available at 19:00: Harbor Table."
        ]
    );
    assert_eq!(t.trace.lock().calls.len(), 1);
    t.close().await;
}

#[tokio::test(start_paused = true)]
async fn merge_guard_expired_deferred_challenge_is_not_spoken() {
    let mut t = Trial::new(
        "en",
        vec![
            delegate("Downtown"),
            preference("silent"),
            preference("resume"),
        ],
        booking_script(),
        3000,
    )
    .await;
    t.say("Book Harbor Table for four under Taylor");
    sleep(Duration::from_secs(2)).await;
    t.say("Silence");
    sleep(Duration::from_secs(65)).await;
    assert_eq!(t.trace.lock().replies.len(), 1);
    t.say("Resume");
    sleep(Duration::from_secs(2)).await;
    assert!(t.rx.try_recv().is_err());
    assert_eq!(
        t.runtime
            .metrics()
            .counter("voice_work_delivery_invalidated_total"),
        1
    );
    assert_eq!(t.trace.lock().calls.len(), 1);
    t.close().await;
}
