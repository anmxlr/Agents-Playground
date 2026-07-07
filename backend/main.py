import os
import json
import asyncio
from fastapi import FastAPI, Request, Response, Query, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import get_settings, update_settings, Settings
from backend.agents import (
    ReActAgent,
    MultiAgentSystem,
    StructuredOutputAgent,
    PlanAndExecuteAgent,
    RAGAgent,
    DatabaseAgent,
    HITLAgent
)

# =====================================================================
# FASTAPI BACKEND SERVER WITH LIVE SSE STREAMING (EDUCATIONAL CORE)
# =====================================================================
# This server hosts the web API and serves the UI files.
# It uses Python's asyncio to run agent scripts in the background
# and streams logs/events to the browser using Server-Sent Events (SSE).
#
# It coordinates:
# 1. Config management (switching between LLM providers and models).
# 2. Async agent tasks (creating, running, and capturing agent output).
# 3. Message Queues (passing token logs and halting for human feedback).

app = FastAPI(title="Agent Academy Sandbox API")

# Enable Cross-Origin Resource Sharing (CORS) to prevent browser blockages
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global dictionary to map unique run IDs to active asyncio queues.
# This is how the server handles human approval. If an agent with ID X is waiting
# for approval, a POST request to /api/approve?run_id=X will fetch the queue from
# this dictionary and push the human's response into it.
active_agent_queues: dict[str, asyncio.Queue] = {}

# -------------------------------------------------------------
# STATIC FILE SERVING ROUTES
# -------------------------------------------------------------

@app.get("/")
async def read_index():
    """Serves the main single-page application dashboard HTML."""
    frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
    return FileResponse(frontend_path)

@app.get("/style.css")
async def read_css():
    """Serves the custom glassmorphic styling sheet."""
    frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "style.css")
    return FileResponse(frontend_path)

@app.get("/app.js")
async def read_js():
    """Serves the frontend interactive UI controller."""
    frontend_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "app.js")
    return FileResponse(frontend_path)

# -------------------------------------------------------------
# CONFIGURATION & SETTINGS ENDPOINTS
# -------------------------------------------------------------

@app.get("/api/settings")
def fetch_settings():
    """Returns the current runtime configuration."""
    return get_settings()

@app.post("/api/settings")
def save_settings(settings: Settings):
    """Updates global runtime config (API keys, LLM urls, model choices)."""
    update_settings(settings)
    return {"status": "success", "message": "Settings updated successfully"}

# -------------------------------------------------------------
# ANNOTATED SOURCE CODE VIEWER ENDPOINT
# -------------------------------------------------------------

@app.get("/api/agent-code")
def get_agent_code(agent_type: str = Query(..., description="The agent type file to load")):
    """
    Reads the Python source code of the requested agent class or provider,
    allowing the frontend to show the annotated code alongside the running agent.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_mapping = {
        "base": os.path.join(base_dir, "agents", "base_agent.py"),
        "react": os.path.join(base_dir, "agents", "react_agent.py"),
        "multi": os.path.join(base_dir, "agents", "multi_agent.py"),
        "structured": os.path.join(base_dir, "agents", "structured_agent.py"),
        "planning": os.path.join(base_dir, "agents", "planning_agent.py"),
        "rag": os.path.join(base_dir, "agents", "rag_agent.py"),
        "db": os.path.join(base_dir, "agents", "db_agent.py"),
        "hitl": os.path.join(base_dir, "agents", "hitl_agent.py"),
        "llm": os.path.join(base_dir, "llm_provider.py")
    }

    file_path = file_mapping.get(agent_type)
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Agent code file not found")

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            code_content = f.read()
        return {"code": code_content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read file: {str(e)}")

# -------------------------------------------------------------
# LIVE STREAMING & EXECUTION AGENTS ENDPOINTS
# -------------------------------------------------------------

class ApprovalPayload(BaseModel):
    user_input: str

@app.post("/api/approve")
async def approve_agent(run_id: str, payload: ApprovalPayload):
    """
    Receives user response from the front-end (approval or edits) and
    injects it back into the queue of the waiting agent task.
    """
    if run_id not in active_agent_queues:
        raise HTTPException(status_code=404, detail="Active agent run not found or expired")
    
    # Fetch queue and push the human's response event into it
    queue = active_agent_queues[run_id]
    await queue.put({
        "type": "human_response",
        "content": payload.user_input
    })
    return {"status": "success", "message": "Feedback forwarded to agent."}

@app.get("/api/run-agent")
async def run_agent(run_id: str, agent_type: str, prompt: str):
    """
    Establishes a Server-Sent Events (SSE) stream.
    Launches the chosen agent in a background task, listens to the event queue,
    and yields JSON-formatted updates to the frontend browser in real time.
    """
    # 1. Initialize queue for this run
    queue = asyncio.Queue()
    active_agent_queues[run_id] = queue

    # 2. Instantiate the correct Agent class
    agent_class_map = {
        "react": ReActAgent,
        "multi": MultiAgentSystem,
        "structured": StructuredOutputAgent,
        "planning": PlanAndExecuteAgent,
        "rag": RAGAgent,
        "db": DatabaseAgent,
        "hitl": HITLAgent
    }

    AgentClass = agent_class_map.get(agent_type.lower())
    if not AgentClass:
        raise HTTPException(status_code=400, detail="Invalid agent type requested")

    agent = AgentClass(queue)

    # 3. Define SSE Generator
    async def sse_event_generator():
        # Spawn the agent's run task in the background.
        # This executes concurrent to the streaming loop.
        agent_task = asyncio.create_task(agent.run(prompt))
        
        try:
            # Loop while the agent is running OR while there are still events in the queue
            while not agent_task.done() or not queue.empty():
                try:
                    # Retrieve the next event from the queue. Timeout after 0.2s if empty
                    # so we can check if the task has finished.
                    event = await asyncio.wait_for(queue.get(), timeout=0.2)
                    
                    # Yield event in the SSE format
                    yield f"data: {json.dumps(event)}\n\n"
                    
                except asyncio.TimeoutError:
                    # Timeout is normal, loop again
                    continue
            
            # 4. Agent completed task: fetch result and emit 'finished' event
            if agent_task.done():
                try:
                    final_result = agent_task.result()
                    yield f"data: {json.dumps({'type': 'finished', 'content': final_result, 'code_step': 'final'})}\n\n"
                except Exception as e:
                    yield f"data: {json.dumps({'type': 'error', 'content': f'Agent execution crashed: {str(e)}', 'code_step': 'error'})}\n\n"
        
        finally:
            # Cleanup queue mapping when connection closes
            if run_id in active_agent_queues:
                del active_agent_queues[run_id]

    # Return the stream using FastAPI StreamingResponse
    return StreamingResponse(sse_event_generator(), media_type="text/event-stream")
