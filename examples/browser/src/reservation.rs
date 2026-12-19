use std::collections::HashMap;
use std::sync::Arc;

use ai_agents::tools::{
    Tool, ToolExecutionContext, ToolOperationKind, ToolResult, ToolSafetyMetadata,
    ToolSideEffectLevel,
};
use async_trait::async_trait;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use voice_live::SessionId;

#[path = "reservation_policy.rs"]
mod policy;
use policy::{Booking, Permit};
pub use policy::{ReservationPolicy, ReservationWorkHost};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RestaurantOption {
    pub id: String,
    pub name: String,
    pub area: String,
    pub available_times: Vec<String>,
    pub parking: bool,
    pub window_seat: bool,
    pub maximum_party_size: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReservationRecord {
    pub status: String,
    pub confirmation_id: String,
    /// The last four characters of `confirmation_id`, ready to read aloud; a model asked to cut them itself read the wrong four in a live check.
    pub confirmation_suffix: String,
    pub restaurant_id: String,
    pub date: String,
    pub time: String,
    pub party_size: u32,
    pub customer_name: String,
    pub window_seat_requested: bool,
}

#[derive(Default)]
pub struct ReservationStore {
    restaurants: Vec<RestaurantOption>,
    reservations_by_key: HashMap<(SessionId, uuid::Uuid), ReservationRecord>,
    permits: HashMap<String, Permit>,
}

impl ReservationStore {
    /// Loads the example restaurants from a YAML list, one file per example language.
    pub fn from_yaml_file(path: &std::path::Path) -> anyhow::Result<Arc<Mutex<Self>>> {
        Self::from_yaml_str(&std::fs::read_to_string(path)?)
    }

    pub fn from_yaml_str(raw: &str) -> anyhow::Result<Arc<Mutex<Self>>> {
        let restaurants: Vec<RestaurantOption> = serde_yaml::from_str(raw)?;
        anyhow::ensure!(!restaurants.is_empty(), "the restaurant list is empty");
        Ok(Arc::new(Mutex::new(Self {
            restaurants,
            ..Self::default()
        })))
    }

    #[cfg(test)]
    fn demo() -> Arc<Mutex<Self>> {
        Self::from_yaml_str(include_str!("../configs/ko/restaurants.yaml")).unwrap()
    }
}

pub struct SearchAvailabilityTool {
    store: Arc<Mutex<ReservationStore>>,
}

impl SearchAvailabilityTool {
    pub fn new(store: Arc<Mutex<ReservationStore>>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl Tool for SearchAvailabilityTool {
    fn id(&self) -> &str {
        "search_availability"
    }

    fn name(&self) -> &str {
        "Search reservation availability"
    }

    fn description(&self) -> &str {
        "Search demo restaurants by area, time, party size, parking, and window seat preference. This tool is read-only."
    }

    fn input_schema(&self) -> Value {
        // Without the list, models invent placeholder areas ("", "general") that match nothing and then report that nothing is available.
        let mut areas: Vec<String> = Vec::new();
        for restaurant in &self.store.lock().restaurants {
            if !areas.contains(&restaurant.area) {
                areas.push(restaurant.area.clone());
            }
        }
        json!({
            "type": "object",
            "properties": {
                "area": {
                    "type": "string",
                    "enum": areas,
                    "description": "Only when the user named one of these areas; omit it to search every area."
                },
                "date": { "type": "string" },
                "time": { "type": "string", "description": "24-hour HH:MM, for example 19:00." },
                "party_size": { "type": "integer", "minimum": 1 },
                "parking_required": { "type": "boolean", "default": false },
                "window_seat_preferred": { "type": "boolean", "default": false }
            },
            "required": ["date", "time", "party_size"]
        })
    }

    async fn execute(&self, args: Value, _ctx: ToolExecutionContext) -> ToolResult {
        // Models often send an empty area when the user named none; that means "any area", not an area called "".
        let area = args
            .get("area")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|area| !area.is_empty());
        let Some(time) = args.get("time").and_then(Value::as_str) else {
            return ToolResult::error("time is required");
        };
        let Some(party_size) = args
            .get("party_size")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0)
        else {
            return ToolResult::error("a positive party_size is required");
        };
        let parking_required = args
            .get("parking_required")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let window_preferred = args
            .get("window_seat_preferred")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let store = self.store.lock();
        let mut matches: Vec<RestaurantOption> = store
            .restaurants
            .iter()
            .filter(|restaurant| {
                area.is_none_or(|area| restaurant.area == area)
                    && restaurant.available_times.iter().any(|slot| slot == time)
                    && restaurant.maximum_party_size >= party_size
                    && (!parking_required || restaurant.parking)
            })
            .cloned()
            .collect();

        if window_preferred {
            matches.sort_by_key(|restaurant| !restaurant.window_seat);
        }

        ToolResult::ok(
            serde_json::to_string(&json!({
                "status": "searched",
                "date": args.get("date").cloned().unwrap_or(Value::Null),
                "time": time,
                "party_size": party_size,
                "options": matches,
            }))
            .unwrap_or_else(|_| "{\"options\":[]}".into()),
        )
    }

    fn safety_metadata(&self) -> ToolSafetyMetadata {
        ToolSafetyMetadata::read_only(ToolOperationKind::Read)
    }
}

pub struct ReserveRestaurantTool {
    store: Arc<Mutex<ReservationStore>>,
}

impl ReserveRestaurantTool {
    pub fn new(store: Arc<Mutex<ReservationStore>>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl Tool for ReserveRestaurantTool {
    fn id(&self) -> &str {
        "reserve_restaurant"
    }

    fn name(&self) -> &str {
        "Reserve a restaurant"
    }

    fn description(&self) -> &str {
        "Request the exact booking reviewed by the user. Only the host can approve it and assign its operation key."
    }

    fn input_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "restaurant_id": { "type": "string" },
                "date": { "type": "string" },
                "time": { "type": "string" },
                "party_size": { "type": "integer", "minimum": 1 },
                "customer_name": { "type": "string", "minLength": 1, "description": "The name the user gave. Never guess it or leave it empty." },
                "window_seat_requested": { "type": "boolean", "default": false }
            },
            "required": [
                "restaurant_id", "date", "time", "party_size",
                "customer_name"
            ]
        })
    }

    async fn execute(&self, args: Value, ctx: ToolExecutionContext) -> ToolResult {
        let Some(sender) = ctx.actor.sender_agent_id else {
            return ToolResult::error("missing execution identity");
        };
        let Ok(booking) = serde_json::from_value::<Booking>(args) else {
            return ToolResult::error("invalid booking");
        };
        // Revocation, final argument checks and the effect share one critical section.
        let mut store = self.store.lock();
        let Some(permit) = store.permits.get(&sender) else {
            return ToolResult::error("host approval required");
        };
        if !permit.allows(&booking) {
            return ToolResult::error("expired or mismatched approval");
        }
        let idempotency_key = permit.key;
        if let Some(existing) = store.reservations_by_key.get(&idempotency_key) {
            if !booking.matches(existing) {
                return ToolResult::error("operation key conflict");
            }
            return ToolResult::ok(serde_json::to_string(existing).unwrap_or_else(|_| "{}".into()));
        }
        let Booking {
            restaurant_id,
            date,
            time,
            party_size,
            customer_name,
            window_seat_requested,
        } = booking;

        let Some(restaurant) = store
            .restaurants
            .iter()
            .find(|restaurant| restaurant.id == restaurant_id)
        else {
            return ToolResult::error("restaurant_id was not found");
        };

        if !restaurant.available_times.iter().any(|slot| slot == &time) {
            return ToolResult::error("the selected time is unavailable");
        }
        if party_size == 0 || restaurant.maximum_party_size < party_size {
            return ToolResult::error("party size exceeds restaurant capacity");
        }

        let confirmation_id = format!("DEMO-{}", uuid::Uuid::new_v4().simple());
        let confirmation_suffix = confirmation_id[confirmation_id.len() - 4..].to_string();
        let record = ReservationRecord {
            status: "committed".into(),
            confirmation_id,
            confirmation_suffix,
            restaurant_id,
            date,
            time,
            party_size,
            customer_name,
            window_seat_requested,
        };

        store
            .reservations_by_key
            .insert(idempotency_key, record.clone());

        ToolResult::ok(serde_json::to_string(&record).unwrap_or_else(|_| "{}".into()))
    }

    fn safety_metadata(&self) -> ToolSafetyMetadata {
        let mut metadata = ToolSafetyMetadata::conservative_unknown();
        metadata.operation = ToolOperationKind::Write;
        metadata.side_effect_level = ToolSideEffectLevel::ExternalWrite;
        metadata.host_dependent = true;
        metadata.supports_cancellation = true;
        // This demo enforces its own scoped permit inside execute, not the SDK's interactive approval UI.
        metadata.default_requires_approval = false;
        metadata.max_output_chars = Some(4_000);
        metadata.max_result_size_chars = Some(4_000);
        metadata
    }
}

pub fn task_tools(store: Arc<Mutex<ReservationStore>>) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(SearchAvailabilityTool::new(Arc::clone(&store))),
        Arc::new(ReserveRestaurantTool::new(store)),
    ]
}

pub fn speculative_tools(store: Arc<Mutex<ReservationStore>>) -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(SearchAvailabilityTool::new(store))]
}

#[cfg(test)]
#[path = "reservation_tests.rs"]
mod evidence_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn context() -> ToolExecutionContext {
        ToolExecutionContext::test("reservation-test")
    }

    #[tokio::test]
    async fn search_filters_pure_read_results() {
        let store = ReservationStore::demo();
        let tool = SearchAvailabilityTool::new(store);

        let result = tool
            .execute(
                json!({
                    "area": "강남",
                    "date": "2026-09-26",
                    "time": "19:00",
                    "party_size": 4,
                    "parking_required": true
                }),
                context(),
            )
            .await;

        assert!(result.success);
        assert!(result.output.contains("gangnam-table"));
        assert!(!result.output.contains("hongdae-kitchen"));
        assert!(tool.safety_metadata().read_only);
    }

    #[tokio::test]
    async fn an_empty_area_searches_every_area() {
        let tool = SearchAvailabilityTool::new(ReservationStore::demo());

        let result = tool
            .execute(
                json!({ "area": "", "date": "2026-09-26", "time": "19:00", "party_size": 2 }),
                context(),
            )
            .await;

        assert!(result.success);
        assert!(result.output.contains("gangnam-table"));
        assert!(result.output.contains("hongdae-kitchen"));
    }

    #[test]
    fn search_schema_lists_the_demo_areas() {
        let tool = SearchAvailabilityTool::new(ReservationStore::demo());
        assert_eq!(
            tool.input_schema()["properties"]["area"]["enum"],
            json!(["강남", "홍대", "성수"])
        );
    }

    #[tokio::test]
    async fn model_confirmation_and_key_do_not_authorize_a_reservation() {
        let store = ReservationStore::demo();
        let tool = ReserveRestaurantTool::new(store);
        let args = json!({
            "restaurant_id": "gangnam-table",
            "date": "2026-09-26",
            "time": "19:00",
            "party_size": 4,
            "customer_name": "홍길동",
            "confirmed": true,
            "idempotency_key": "turn-1-reservation"
        });

        assert!(!tool.execute(args, context()).await.success);
        assert!(tool.store.lock().reservations_by_key.is_empty());

        let rejected = tool
            .execute(
                json!({
                    "restaurant_id": "gangnam-table",
                    "date": "2026-09-26",
                    "time": "19:00",
                    "party_size": 4,
                    "customer_name": "홍길동",
                    "confirmed": false,
                    "idempotency_key": "turn-2-reservation"
                }),
                context(),
            )
            .await;
        assert!(!rejected.success);
    }
}
