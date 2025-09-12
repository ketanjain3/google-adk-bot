import os
import asyncio
from typing import Optional, Dict

from dotenv import load_dotenv
from google.adk.agents import Agent, LlmAgent, BaseAgent, callback_context, InvocationContext
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService, Session
from google.genai import types
from google.adk.events import Event

load_dotenv()

# --- 1. The Custom StatefulRunner ---
# This is the core of the solution. We extend the default Runner.

class StatefulRunner(Runner):
    """
    A custom Runner that continues the conversation from the last active agent
    in the session, rather than always starting from the root agent.
    """

    async def _get_agent_to_run(self, session: Session) -> BaseAgent:
        """Determines which agent should handle the current turn."""
        active_agent_name = session.state.get("__adk_active_agent__")
        
        if active_agent_name:
            print(f"    [StatefulRunner] Found active agent in state: '{active_agent_name}'. Attempting to find it.")
            # We need to search the agent hierarchy to find the instance by name.
            found_agent = self._find_agent_by_name(self.agent, active_agent_name)
            if found_agent:
                print(f"    [StatefulRunner] Activating '{found_agent.name}' directly.")
                return found_agent
            else:
                print(f"    [StatefulRunner] WARNING: Could not find agent '{active_agent_name}'. Defaulting to root.")
        
        print("    [StatefulRunner] No active agent in state. Activating root agent.")
        return self.agent # Default to the root agent

    def _find_agent_by_name(self, current_agent: BaseAgent, name: str) -> Optional[BaseAgent]:
        """Recursively searches for an agent by name in the hierarchy."""
        if current_agent.name == name:
            return current_agent
        for sub_agent in current_agent.sub_agents:
            found = self._find_agent_by_name(sub_agent, name)
            if found:
                return found
        return None

    # Override the agent property to dynamically return the appropriate agent
    async def _get_current_agent(self, session):
        """Get the current agent based on session state"""
        return await self._get_agent_to_run(session)
        
    async def run_session_async(self, session, new_message, **kwargs):
        """Override to use dynamic agent selection"""
        # Get the agent to run for this session
        agent_to_run = await self._get_current_agent(session)
        
        # Temporarily replace the root agent
        original_agent = self.agent
        self.agent = agent_to_run
        
        try:
            # Use the parent's implementation
            async for event in super().run_session_async(session, new_message, **kwargs):
                yield event
        finally:
            # Restore the original agent
            self.agent = original_agent

# --- 2. Setup Agents and Tools ---
async def activation_logger_callback(callback_context: callback_context):
    agent_name = callback_context.agent_name
    print(f"\n    [--- ACTIVATION LOG ---] Agent '{agent_name}' is now running.")

def book_room(guest_name: str, check_in_date: str, check_out_date: str) -> Dict:
    print(f"      --> TOOL: book_room executed for {guest_name} from {check_in_date} to {check_out_date}")
    return {"status": "success", "message": f"Room booked for {guest_name}."}

reception_agent = LlmAgent(
    model="gemini-1.5-flash", name="ReceptionAgent",
    instruction="You are a receptionist. Your only job is to get a guest's name, check-in date, and check-out date, and then use the `book_room` tool.",
    description="Handles all hotel room bookings for guests.",
    tools=[book_room],
    before_agent_callback=activation_logger_callback
)

# We remove the callback from the manager to make the proof clearer.
# It should ONLY run on the first turn.
manager_agent = LlmAgent(
    model="gemini-1.5-flash", name="ManagerAgent",
    instruction="You are the Hotel Manager. Greet the user and delegate booking tasks to the 'ReceptionAgent'.",
    sub_agents=[reception_agent],
    before_agent_callback=activation_logger_callback
)

# --- 3. Main Execution Logic ---
async def run_stateful_handoff_proof():
    print("--- Setting up Hotel System with a StatefulRunner ---")
    session_service = InMemorySessionService()
    
    # Use our new StatefulRunner instead of the default Runner
    runner = StatefulRunner(
        agent=manager_agent,
        app_name="hotel_app",
        session_service=session_service
    )
    
    session = await session_service.create_session(app_name="hotel_app", user_id="guest_789", session_id="convo_3")

    async def interact(query: str):
        print(f"\n{'='*25}\n👤 User: {query}\n{'='*25}")
        message = types.Content(role="user", parts=[types.Part(text=query)])
        final_response = "..."
        async for event in runner.run_async(user_id="guest_789", session_id="convo_3", new_message=message):
            if event.is_final_response() and event.content:
                final_response = event.content.parts[0].text.strip()
        print(f"🤖 Agent Response: {final_response}")

    # --- Simulate a multi-turn conversation that should stay with the ReceptionAgent ---
    print("\n>>> Turn 1: User initiates booking. Expect Manager to run and handoff.")
    await interact("I want to make a booking.")
    
    print("\n>>> Turn 2: User provides name. Expect ONLY ReceptionAgent to run.")
    await interact("My name is Ketan.")

    print("\n>>> Turn 3: User provides dates. Expect ONLY ReceptionAgent to run again.")
    await interact("I'll stay from Dec 24 to Dec 26, 2024.")

if __name__ == "__main__":
    if not os.environ.get("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY environment variable is not set.")
        exit(1)
    asyncio.run(run_stateful_handoff_proof())