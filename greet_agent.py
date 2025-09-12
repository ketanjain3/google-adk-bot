import os
import asyncio
import json
from typing import Dict, List, Any

from dotenv import load_dotenv

# Correct ADK imports
from google.adk.agents import Agent, LlmAgent, BaseAgent, CallbackContext
from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService, Session
from google.genai import types

# Load environment variables from a .env file
load_dotenv()


# --- Callback to prove which agent is running ---
async def activation_logger_callback(callback_context: CallbackContext):
    """Prints a log with the name of the activated agent."""
    agent_name = callback_context.agent_name
    print(f"    [--- ACTIVATION LOG ---] Agent '{agent_name}' is now running.")


# --- 1. Define Tools and Agents ---
def book_room(guest_name: str, check_in_date: str, check_out_date: str) -> Dict:
    """Books a room for a guest with the given details."""
    print(f"      --> TOOL: book_room executed for {guest_name} from {check_in_date} to {check_out_date}")
    return {"status": "success", "message": f"Room booked for {guest_name}."}

reception_agent = LlmAgent(
    model="gemini-1.5-flash", name="ReceptionAgent",
    instruction="You are a receptionist. Your only job is to get a guest's name, check-in date, and check-out date, and then use the `book_room` tool.",
    description="Handles all hotel room bookings for guests.",
    tools=[book_room],
    before_agent_callback=activation_logger_callback
)

manager_agent = LlmAgent(
    model="gemini-1.5-flash", name="ManagerAgent",
    instruction="You are the Hotel Manager. Greet the user and delegate booking tasks to the 'ReceptionAgent'.",
    # CRITICAL: The manager must know about its sub-agents for the Runner to find them.
    sub_agents=[reception_agent],
    before_agent_callback=activation_logger_callback
)


# --- 2. OpenAI History with a Pre-defined Handoff ---
openai_history = [
    {"role": "user", "content": "I want to make a booking."},
    # The manager's turn includes both a text response and the hand-off action
    {"role": "assistant", "content": "Certainly! I'll connect you with our receptionist to handle that. What is your name?"},
    {
        "role": "assistant",  
        "content": "",
        "tool_calls": [{
            "id": "call_manager_to_reception",
            "type": "function",
            "function": {
                "name": "transfer_to_agent",
                "arguments": "{\"agent_name\": \"ReceptionAgent\"}"
            }
        }]
    }
    # The next message will be from the user, directed to the ReceptionAgent
]

# --- 3. Enhanced Conversion Function (Handles Text and Tool Calls) ---
def convert_openai_to_adk_events(
    history: List[Dict[str, any]], manager_agent_name: str
) -> List[Event]:
    """Converts OpenAI history, including transfers, to ADK Events."""
    adk_events = []
    for message in history:
        role = message.get("role")
        
        if "content" in message and message["content"] is not None:
            event_author = "user" if role == "user" else manager_agent_name
            content_role = "user" if role == "user" else "model"
            adk_events.append(Event(author=event_author, content=types.Content(role=content_role, parts=[types.Part(text=message["content"])])))
        
        elif "tool_calls" in message:
            for tool_call in message["tool_calls"]:
                function_info = tool_call.get("function", {})
                tool_name = function_info.get("name")
                
                if tool_name == "transfer_to_agent":
                    arguments = json.loads(function_info.get("arguments", "{}"))
                    target_agent = arguments.get("agent_name")
                    if target_agent:
                        actions = EventActions(transfer_to_agent=target_agent)
                        adk_events.append(Event(
                            author=manager_agent_name,
                            content=types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=tool_name, args=arguments))]),
                            actions=actions
                        ))
    return adk_events


# --- 4. Main Execution Logic ---
async def run_agent_with_preloaded_handoff():
    print("--- Setting up Hotel System for Pre-loaded Handoff Proof ---")
    session_service = InMemorySessionService()
    # The runner is initialized with the ManagerAgent as the root.
    # It will read the history to decide who runs next.
    runner = Runner(agent=manager_agent, app_name="hotel_app", session_service=session_service)
    session = await session_service.create_session(app_name="hotel_app", user_id="guest_789", session_id="convo_3")

    # Convert and load the history
    adk_history = convert_openai_to_adk_events(openai_history, manager_agent.name)
    for event in adk_history:
        await session_service.append_event(session, event)

    # Verify the loaded history
    loaded_session = await session_service.get_session(app_name="hotel_app", user_id="guest_789", session_id="convo_3")
    print("\n--- Conversation History Loaded into Session ---")
    for event in loaded_session.events:
        part = event.content.parts[0] if event.content and event.content.parts else None
        if not part: continue
        if part.text:
            print(f"  {event.author} ({event.content.role}): {part.text}")
        elif part.function_call:
            print(f"  {event.author} ({event.content.role}): (Tool Call: {part.function_call.name} -> {part.function_call.args})")
    print("---------------------------------------------")

    # The new user message, which should be handled by the ReceptionAgent
    new_query = "can i talk to the manager."
    
    # --- Simulate the next turn ---
    print(f"\n{'='*25}\n👤 User: {new_query}\n{'='*25}")
    message = types.Content(role="user", parts=[types.Part(text=new_query)])
    final_response = "..."
    async for event in runner.run_async(user_id="guest_789", session_id="convo_3", new_message=message):
        if event.is_final_response() and event.content:
            final_response = event.content.parts[0].text.strip()
    print(f"🤖 Agent Response: {final_response}")


# --- 5. Script Entrypoint ---
if __name__ == "__main__":
    if not os.environ.get("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY environment variable is not set.")
        exit(1)
    asyncio.run(run_agent_with_preloaded_handoff())