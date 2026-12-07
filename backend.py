import os
import certifi
from dotenv import load_dotenv

load_dotenv()
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import json
import operator
import uuid
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from mcp_client import (
    aextract_destination,
    aviation_mcp_call,
    forecast_mcp_search,
    tavily_mcp_search,
    weather_mcp_search,
)


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. "
            "Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")


# =========================
# LLM
# =========================
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
)


# =========================
# State
# =========================
class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str

    # Supervisor + guardrail + intent state
    guardrail_allowed: bool
    guardrail_reason: str
    planning_mode: Literal["plan", "lookup"]
    selected_agents: list[str]
    trip_constraints: dict[str, Any]
    supervisor_reasoning: str

    # Specialist gatherer results
    flight_results: str
    hotel_results: str
    weather_results: str

    # Synthesis + HITL state
    budget_results: str
    itinerary: str
    approval_request: str
    approved: bool
    human_feedback: str
    final_response: str

    # Reducer-backed counter so parallel branches can increment safely
    llm_calls: Annotated[int, operator.add]


# =========================
# Shared helpers
# =========================
GATHER_AGENTS = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
]

AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]

KNOWN_AGENTS = set(AGENT_ORDER)


async def _llm_text(system_prompt: str, user_prompt: str) -> str:
    response = await llm.ainvoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    return str(response.content)


def _json_from_llm(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object returned by the model."""
    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError("The model did not return a JSON object.")

    return json.loads(text[start : end + 1])


def _empty_constraints() -> dict[str, Any]:
    return {
        "destination": "",
        "origin": "",
        "duration": "",
        "budget": "",
        "travel_style": "",
        "special_preferences": [],
    }


# =========================
# Supervisor Agent + Input Guardrail + Intent Classifier
# =========================
async def supervisor_agent(state: TravelState):
    query = state["user_query"]
    llm_calls_delta = 0

    guardrail_prompt = f"""
Determine whether the following request belongs to travel planning or travel
information. Valid requests can include destinations, flights, hotels, weather,
budgets, visas, transportation, sightseeing, food, packing, or itineraries.

Block clearly unrelated requests and requests asking for harmful or illegal
instructions. Do not block a valid travel request merely because some details
are missing.

Return strict JSON only:
{{
  "allowed": true,
  "reason": ""
}}

User request:
{query}
"""

    # Fail open on parser/model errors so a temporary JSON-format issue does not
    # break valid travel requests.
    try:
        guardrail_raw = await _llm_text(
            "You are the input guardrail for a travel-planning application. "
            "Return strict JSON only.",
            guardrail_prompt,
        )
        guardrail_result = _json_from_llm(guardrail_raw)
        allowed = bool(guardrail_result.get("allowed", True))
        guardrail_reason = str(guardrail_result.get("reason", "")).strip()
        llm_calls_delta += 1
    except Exception as exc:
        print(f"Guardrail fallback used: {exc}")
        allowed = True
        guardrail_reason = "Guardrail validation fallback allowed the request."

    if not allowed:
        reason = guardrail_reason or (
            "TripMate AI can only help with travel-planning requests. "
            "Please ask about a destination, flight, hotel, weather, budget, "
            "or itinerary."
        )
        return {
            "guardrail_allowed": False,
            "guardrail_reason": reason,
            "planning_mode": "lookup",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": reason,
            "final_response": reason,
            "messages": [AIMessage(content=f"Guardrail blocked request: {reason}")],
            "llm_calls": llm_calls_delta,
        }

    supervisor_prompt = f"""
You are the supervisor of a multi-agent travel-planning system.
Classify the user's intent and choose only the specialist agents needed.

Planning modes:
- "lookup": The user is asking for specific travel information only (e.g., only flights, airlines, airports, weather forecast, hotel recommendations, or a quick cost check) without asking for a trip plan or day-by-day itinerary.
- "plan": The user wants a trip plan, multi-day itinerary, or comprehensive end-to-end travel planning.

Available agents:
- flight_agent: flights, airports, airlines, routes, airfare, or booking advice
- hotel_agent: hotels, accommodation, neighborhoods, or places to stay
- weather_agent: weather, climate, season, forecast, or packing advice
- budget_agent: cost, affordability, price limits, or budget feasibility
- itinerary_agent: creates a day-by-day draft travel plan for human approval (only include when planning_mode is "plan")

Return strict JSON only using this schema:
{{
  "planning_mode": "plan",
  "selected_agents": ["flight_agent", "hotel_agent", "weather_agent", "budget_agent", "itinerary_agent"],
  "trip_constraints": {{
    "destination": "",
    "origin": "",
    "duration": "",
    "budget": "",
    "travel_style": "",
    "special_preferences": []
  }},
  "reasoning": ""
}}

User request:
{query}
"""

    try:
        supervisor_raw = await _llm_text(
            "You route work to travel specialist agents. Return strict JSON only.",
            supervisor_prompt,
        )
        parsed = _json_from_llm(supervisor_raw)
        raw_mode = str(parsed.get("planning_mode", "plan")).strip().lower()
        planning_mode: Literal["plan", "lookup"] = (
            "lookup" if raw_mode == "lookup" else "plan"
        )

        requested_agents = parsed.get("selected_agents", [])
        selected_agents = [
            name
            for name in AGENT_ORDER
            if name in requested_agents and name in KNOWN_AGENTS
        ]

        if planning_mode == "plan":
            if "itinerary_agent" not in selected_agents:
                selected_agents.append("itinerary_agent")
        else:
            # Decouple lookup queries from draft itinerary & HITL approval.
            selected_agents = [
                name for name in selected_agents if name != "itinerary_agent"
            ]

        constraints = _empty_constraints()
        parsed_constraints = parsed.get("trip_constraints", {})
        if isinstance(parsed_constraints, dict):
            constraints.update(parsed_constraints)

        reasoning = str(parsed.get("reasoning", "")).strip()
        llm_calls_delta += 1
    except Exception as exc:
        print(f"Supervisor fallback used: {exc}")
        planning_mode = "plan"
        selected_agents = AGENT_ORDER.copy()
        constraints = _empty_constraints()
        reasoning = (
            "Supervisor parsing failed, so the full travel planning workflow "
            "was selected as a safe fallback."
        )

    return {
        "guardrail_allowed": True,
        "guardrail_reason": guardrail_reason,
        "planning_mode": planning_mode,
        "selected_agents": selected_agents,
        "trip_constraints": constraints,
        "supervisor_reasoning": reasoning,
        "messages": [
            AIMessage(
                content=f"Supervisor routed request in '{planning_mode}' mode."
            )
        ],
        "llm_calls": llm_calls_delta,
    }


# =========================
# Guardrail blocked response
# =========================
async def guardrail_blocked_agent(state: TravelState):
    reason = state.get("final_response") or state.get("guardrail_reason") or (
        "This request was blocked by the travel input guardrail."
    )
    return {
        "final_response": reason,
        "messages": [AIMessage(content=reason)],
    }


# =========================
# Parallel Gatherer Agents
# =========================
FLIGHT_AGENT_PROMPT = """
You are a travel flight expert.

User Query:
{query}

Airport Information:
{airport_data}

Airline Information:
{airline_data}

Generate:
1. Likely departure airport
2. Likely arrival airport
3. Airlines serving this route
4. Typical flight duration
5. Estimated airfare range
6. Peak season pricing warning
7. Booking advice

Return concise travel guidance.
"""


async def flight_agent(state: TravelState):
    print("\nINSIDE FLIGHT AGENT\n")
    query = state["user_query"]
    llm_calls_delta = 0

    try:
        airports = await aviation_mcp_call("list_airports")
        airlines = await aviation_mcp_call("list_airlines")

        prompt = FLIGHT_AGENT_PROMPT.format(
            query=query,
            airport_data=str(airports)[:3000],
            airline_data=str(airlines)[:3000],
        )

        response = await llm.ainvoke(
            [
                SystemMessage(content="You are an expert travel flight planner."),
                HumanMessage(content=prompt),
            ]
        )
        flight_data = str(response.content)
        llm_calls_delta += 1
    except Exception as exc:
        flight_data = f"Flight information unavailable: {exc}"

    return {
        "flight_results": flight_data,
        "messages": [AIMessage(content="Flight recommendations generated")],
        "llm_calls": llm_calls_delta,
    }


async def hotel_agent(state: TravelState):
    query = f"Best hotels for {state['user_query']}"

    try:
        hotel_results = await tavily_mcp_search(query)
    except Exception as exc:
        print(
            f"HOTEL AGENT MCP ERROR: {type(exc).__name__}: {exc}",
            flush=True,
        )
        hotel_results = (
            "Live hotel search is temporarily unavailable. "
            "Provide general accommodation and neighborhood "
            "guidance based on the destination and clearly "
            "label it as non-live advice."
        )

    return {
        "hotel_results": str(hotel_results),
        "messages": [AIMessage(content="Hotel information processed.")],
    }


async def weather_agent(state: TravelState):
    llm_calls_delta = 0
    try:
        city = await aextract_destination(state["user_query"])
        llm_calls_delta += 1
    except Exception:
        city = state.get("trip_constraints", {}).get("destination", "") or "the destination"

    try:
        weather_data = await weather_mcp_search(city)
        forecast_data = await forecast_mcp_search(city)

        weather_results = f"""
Current Weather:
{weather_data}

Forecast:
{forecast_data}
"""
    except Exception as exc:
        print(
            f"WEATHER AGENT MCP ERROR: {type(exc).__name__}: {exc}",
            flush=True,
        )
        weather_results = (
            f"Live weather information for {city} "
            "is temporarily unavailable. Give general "
            "seasonal guidance and advise the traveler "
            "to verify the forecast before departure."
        )

    return {
        "weather_results": weather_results,
        "messages": [AIMessage(content="Weather information processed.")],
        "llm_calls": llm_calls_delta,
    }


# =========================
# Fan-in Barrier
# =========================
async def synthesis_router(state: TravelState):
    """Synchronization barrier after parallel gatherer nodes."""
    return {}


# =========================
# Sequential Synthesis & HITL Agents
# =========================
async def budget_agent(state: TravelState):
    prompt = f"""
Analyze whether this trip is realistic for the user's budget.

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Results:
{state.get('flight_results', '')}

Hotel Results:
{state.get('hotel_results', '')}

Weather Results:
{state.get('weather_results', '')}

Return:
1. Estimated cost categories
2. Budget risk areas
3. Money-saving suggestions
4. Overall feasibility

If exact live prices are unavailable, clearly label estimates as approximate.
"""

    response = await llm.ainvoke(
        [
            SystemMessage(content="You are a practical travel budget analyst."),
            HumanMessage(content=prompt),
        ]
    )

    return {
        "budget_results": str(response.content),
        "messages": [AIMessage(content="Budget assessment generated.")],
        "llm_calls": 1,
    }


async def itinerary_agent(state: TravelState):
    prior_draft = state.get("itinerary", "")
    feedback = state.get("human_feedback", "").strip()

    revision_block = ""
    if prior_draft and feedback:
        revision_block = f"""
Previous Draft Itinerary:
{prior_draft}

Human Revision Feedback (MUST be applied):
{feedback}
"""

    prompt = f"""
Create a complete travel itinerary.

User Query:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Results:
{state.get('flight_results', '')}

Hotel Results:
{state.get('hotel_results', '')}

Weather Results:
{state.get('weather_results', '')}

Budget Results:
{state.get('budget_results', '')}
{revision_block}
Make the itinerary practical, budget-aware, and easy to follow.
Create a clear draft that is ready for human review.
"""

    response = await llm.ainvoke(
        [
            SystemMessage(content="You are an expert travel planner."),
            HumanMessage(content=prompt),
        ]
    )

    approval_request = (
        "Please review the generated draft itinerary. Approve it to create the "
        "final polished plan, or provide feedback for revision."
    )

    return {
        "itinerary": str(response.content),
        "approval_request": approval_request,
        "messages": [AIMessage(content="Draft itinerary created for human review.")],
        "llm_calls": 1,
    }


async def human_approval_agent(state: TravelState):
    # Do not wrap interrupt() in try/except. LangGraph uses it to pause execution.
    review = interrupt(
        {
            "question": "Do you approve this itinerary?",
            "draft_itinerary": state.get("itinerary", ""),
            "approval_request": state.get("approval_request", ""),
            "selected_agents": state.get("selected_agents", []),
            "supervisor_reasoning": state.get("supervisor_reasoning", ""),
            "expected_response": {
                "approved": True,
                "feedback": "Optional revision feedback",
            },
        }
    )

    approved = bool(review.get("approved", False))
    human_feedback = str(review.get("feedback", "")).strip()

    return {
        "approved": approved,
        "human_feedback": human_feedback,
        "messages": [AIMessage(content="Human approval step completed.")],
    }


async def final_agent(state: TravelState):
    planning_mode = state.get("planning_mode", "plan")

    if planning_mode == "lookup":
        final_prompt = f"""
Answer the user's specific travel inquiry directly using the gathered results.
Only include sections that are relevant to what the user asked—do NOT invent a
multi-day itinerary or unrelated sections if they were not requested.

User Request:
{state['user_query']}

Trip Constraints:
{state.get('trip_constraints', {})}

Flight Information:
{state.get('flight_results', '')}

Hotel Information:
{state.get('hotel_results', '')}

Weather Information:
{state.get('weather_results', '')}

Budget Analysis:
{state.get('budget_results', '')}

Important:
- Be clear, concise, and practical.
- Mention when live pricing or real-time availability is unavailable.
"""
    else:
        review_instruction = (
            "The user approved the draft. Preserve its decisions while polishing it."
            if state.get("approved", False)
            else f"Incorporate this feedback: {state.get('human_feedback', '')}"
        )

        final_prompt = f"""
Generate the final travel response for the user.

Human Review:
{review_instruction}

User Request:
{state['user_query']}

Supervisor Constraints:
{state.get('trip_constraints', {})}

Flights:
{state.get('flight_results', '')}

Hotels:
{state.get('hotel_results', '')}

Weather:
{state.get('weather_results', '')}

Budget Analysis:
{state.get('budget_results', '')}

Approved Draft Itinerary:
{state.get('itinerary', '')}

Format the final answer beautifully using these sections:
1. Trip Summary
2. Flight Information
3. Hotel Suggestions
4. Weather Information
5. Day-by-Day Itinerary
6. Estimated Budget
7. Final Recommendations

Important:
- Be clear and practical.
- Mention that live flight APIs may not provide ticket prices when pricing is unavailable.
- Include weather-based travel advice.
"""

    response = await llm.ainvoke(
        [
            SystemMessage(
                content="You are a professional AI travel booking assistant."
            ),
            HumanMessage(content=final_prompt),
        ]
    )

    return {
        "final_response": str(response.content),
        "messages": [response],
        "llm_calls": 1,
    }


# =========================
# Hybrid Routing Logic
# =========================
def route_from_supervisor(state: TravelState) -> str | list[Send]:
    if not state.get("guardrail_allowed", True):
        return "guardrail_blocked"

    selected = state.get("selected_agents", [])
    gatherers = [agent for agent in GATHER_AGENTS if agent in selected]

    if gatherers:
        return [Send(agent, state) for agent in gatherers]

    return "synthesis_router"


def route_after_gather(state: TravelState) -> str:
    selected = state.get("selected_agents", [])
    if "budget_agent" in selected:
        return "budget_agent"

    if state.get("planning_mode", "plan") == "plan" or "itinerary_agent" in selected:
        return "itinerary_agent"

    return "final_agent"


def route_after_budget(state: TravelState) -> str:
    selected = state.get("selected_agents", [])
    if state.get("planning_mode", "plan") == "plan" or "itinerary_agent" in selected:
        return "itinerary_agent"

    return "final_agent"


def route_after_approval(state: TravelState) -> str:
    if state.get("approved", False):
        return "final_agent"
    return "itinerary_agent"


# =========================
# Build Graph
# =========================
def build_travel_graph() -> StateGraph:
    builder = StateGraph(TravelState)

    builder.add_node("supervisor", supervisor_agent)
    builder.add_node("guardrail_blocked", guardrail_blocked_agent)
    builder.add_node("flight_agent", flight_agent)
    builder.add_node("hotel_agent", hotel_agent)
    builder.add_node("weather_agent", weather_agent)
    builder.add_node("synthesis_router", synthesis_router)
    builder.add_node("budget_agent", budget_agent)
    builder.add_node("itinerary_agent", itinerary_agent)
    builder.add_node("human_approval", human_approval_agent)
    builder.add_node("final_agent", final_agent)

    builder.add_edge(START, "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "guardrail_blocked": "guardrail_blocked",
            "flight_agent": "flight_agent",
            "hotel_agent": "hotel_agent",
            "weather_agent": "weather_agent",
            "synthesis_router": "synthesis_router",
        },
    )

    # Parallel gatherers converge at synthesis_router
    builder.add_edge("flight_agent", "synthesis_router")
    builder.add_edge("hotel_agent", "synthesis_router")
    builder.add_edge("weather_agent", "synthesis_router")

    builder.add_conditional_edges(
        "synthesis_router",
        route_after_gather,
        {
            "budget_agent": "budget_agent",
            "itinerary_agent": "itinerary_agent",
            "final_agent": "final_agent",
        },
    )

    builder.add_conditional_edges(
        "budget_agent",
        route_after_budget,
        {
            "itinerary_agent": "itinerary_agent",
            "final_agent": "final_agent",
        },
    )

    builder.add_edge("itinerary_agent", "human_approval")

    builder.add_conditional_edges(
        "human_approval",
        route_after_approval,
        {
            "final_agent": "final_agent",
            "itinerary_agent": "itinerary_agent",
        },
    )

    builder.add_edge("final_agent", END)
    builder.add_edge("guardrail_blocked", END)

    return builder


graph = build_travel_graph()

# =========================
# Async PostgreSQL Checkpointer Lifecycle
# =========================
_pool: AsyncConnectionPool | None = None
_checkpointer: AsyncPostgresSaver | None = None
travel_graph = None


async def init_travel_graph():
    """Initialize the async PostgreSQL pool, checkpointer, and compiled graph."""
    global _pool, _checkpointer, travel_graph

    if travel_graph is not None:
        return travel_graph

    database_url = get_database_url()
    _pool = AsyncConnectionPool(
        conninfo=database_url,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
        },
        open=False,
    )
    await _pool.open()

    _checkpointer = AsyncPostgresSaver(_pool)
    await _checkpointer.setup()

    travel_graph = graph.compile(checkpointer=_checkpointer)
    return travel_graph


async def close_travel_graph():
    """Close the async PostgreSQL connection pool on shutdown."""
    global _pool, _checkpointer, travel_graph

    if _pool is not None:
        await _pool.close()

    _pool = None
    _checkpointer = None
    travel_graph = None


# =========================
# FastAPI-facing async helpers
# =========================
def _interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        return None

    first_interrupt = interrupts[0]
    payload = getattr(first_interrupt, "value", first_interrupt)
    return payload if isinstance(payload, dict) else {"value": payload}


def _serialize_result(
    result: dict[str, Any],
    thread_id: str,
) -> dict[str, Any]:
    messages = result.get("messages", [])
    last_message = messages[-1].content if messages else ""
    answer = result.get("final_response") or last_message
    interrupt_payload = _interrupt_payload(result)

    if interrupt_payload:
        answer = interrupt_payload.get("draft_itinerary") or result.get(
            "itinerary", ""
        )

    return {
        "thread_id": thread_id,
        "answer": answer,
        "planning_mode": result.get("planning_mode", "plan"),
        "requires_approval": interrupt_payload is not None,
        "approval_request": (
            interrupt_payload.get("approval_request", "")
            if interrupt_payload
            else result.get("approval_request", "")
        ),
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "budget_results": result.get("budget_results", ""),
        "itinerary": (
            interrupt_payload.get("draft_itinerary", "")
            if interrupt_payload
            else result.get("itinerary", "")
        ),
        "selected_agents": result.get("selected_agents", []),
        "trip_constraints": result.get("trip_constraints", {}),
        "supervisor_reasoning": result.get("supervisor_reasoning", ""),
        "guardrail_allowed": result.get("guardrail_allowed", True),
        "guardrail_reason": result.get("guardrail_reason", ""),
        "approved": result.get("approved"),
        "human_feedback": result.get("human_feedback", ""),
        "llm_calls": result.get("llm_calls", 0),
    }


async def run_travel_agent(user_input: str, thread_id: str | None = None):
    """Start a new travel-planning run; pauses at HITL only in 'plan' mode."""
    compiled_graph = await init_travel_graph()

    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {"configurable": {"thread_id": thread_id}}

    result = await compiled_graph.ainvoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "guardrail_allowed": True,
            "guardrail_reason": "",
            "planning_mode": "plan",
            "selected_agents": [],
            "trip_constraints": _empty_constraints(),
            "supervisor_reasoning": "",
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "budget_results": "",
            "itinerary": "",
            "approval_request": "",
            "approved": False,
            "human_feedback": "",
            "final_response": "",
            "llm_calls": 0,
        },
        config=config,
    )

    return _serialize_result(result, thread_id)


async def resume_travel_agent(
    thread_id: str,
    approved: bool,
    feedback: str = "",
):
    """Resume a paused LangGraph thread after human review."""
    if not thread_id:
        raise ValueError("thread_id is required to resume a travel plan.")

    compiled_graph = await init_travel_graph()
    config = {"configurable": {"thread_id": thread_id}}

    result = await compiled_graph.ainvoke(
        Command(
            resume={
                "approved": approved,
                "feedback": feedback.strip(),
            }
        ),
        config=config,
    )

    return _serialize_result(result, thread_id)
