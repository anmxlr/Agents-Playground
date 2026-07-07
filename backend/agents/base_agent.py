import asyncio
from typing import Any, Dict, Optional

# =====================================================================
# BASE AGENT ARCHITECTURE (STREAMING ENGINE)
# =====================================================================
# In an agentic framework, we need a way to monitor what the agent is doing.
# Instead of a silent block that takes a request and returns a response,
# our BaseAgent outputs a stream of structured Events in real time:
# - 'thought': The agent's reasoning processes.
# - 'tool_start' / 'tool_end': When external tools are called.
# - 'token': Raw text tokens as they stream from the LLM.
# - 'code_step': Signals the UI to highlight specific parts of the code.
# - 'approval_required': Pauses execution for human intervention.

class BaseAgent:
    """
    An abstract foundation for all educational agents in this project.
    Provides utility methods to stream thoughts, tools, and code-highlights
    down to the client UI.
    """
    def __init__(self, event_queue: asyncio.Queue):
        # We pass an asyncio.Queue from the FastAPI route.
        # Whenever this agent runs a step, it pushes an event to this queue.
        # FastAPI reads this queue and formats it as a Server-Sent Event (SSE).
        self.event_queue = event_queue

    async def send_event(self, event_type: str, content: Any, code_step: Optional[str] = None):
        """
        Pushes a structured event dictionary onto the async queue.
        The frontend reads these events to update the UI cards and highlight code.
        """
        event = {
            "type": event_type,
            "content": content,
            "code_step": code_step # Key string corresponding to frontend code highlights
        }
        await self.event_queue.put(event)

    async def log_step(self, message: str, code_step: str):
        """Logs a basic processing phase, like 'Initializing database schema' or 'Parsing JSON'."""
        await self.send_event("log", message, code_step)

    async def log_thought(self, thought: str, code_step: str):
        """Logs the agent's internal cognitive reasoning card."""
        await self.send_event("thought", thought, code_step)

    async def log_tool_start(self, tool_name: str, tool_args: str, code_step: str):
        """Logs that a tool has been invoked with specific parameters."""
        await self.send_event("tool_start", {"name": tool_name, "args": tool_args}, code_step)

    async def log_tool_end(self, tool_name: str, result: str, code_step: str):
        """Logs the result/output returned from an executed tool."""
        await self.send_event("tool_end", {"name": tool_name, "result": result}, code_step)

    async def send_token(self, token: str, code_step: str):
        """Streams a single text character or word to show live typing."""
        await self.send_event("token", token, code_step)

    async def request_approval(self, prompt: str, action: str, code_step: str) -> str:
        """
        Pauses agent execution and prompts the user for verification or modification.
        Used exclusively in human-in-the-loop flows.
        """
        # 1. Send the special approval request event to the frontend
        await self.send_event("approval_required", {"prompt": prompt, "action": action}, code_step)
        
        # 2. Block and wait for a response on the queue.
        # The FastAPI endpoint will receive the user's decision from the browser
        # and push it back into the agent's queue.
        while True:
            # We fetch from the queue. We need to ignore non-approval response items.
            item = await self.event_queue.get()
            if isinstance(item, dict) and item.get("type") == "human_response":
                user_input = item.get("content", "")
                await self.log_step(f"Received human input: '{user_input}'", code_step)
                return user_input
            # If it's not a human_response, we put it back so others can read it
            # (though in a single-agent queue, only human response should block here)
            await asyncio.sleep(0.1)

    async def run(self, prompt: str) -> str:
        """
        Must be implemented by subclasses to perform the agent's main logic loop.
        """
        raise NotImplementedError("Subclasses must implement run(self, prompt)")
