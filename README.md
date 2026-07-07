# ⚡ Agent Academy: Interactive AI Agents Sandbox

Welcome to **Agent Academy**, a premium, offline-first educational sandbox designed to teach you how AI agents think, coordinate, parse structured inputs, query databases, and consult knowledge bases.

Every API call, tool execution, state transition, and parsing step is heavily annotated with beginner-friendly comments. The visual front-end dashboard tracks agent runs, rendering live reasoning logs alongside the active Python code lines.

---

## 🚀 Features & Agent Architectures

1. **🧠 ReAct (Reason + Action) Agent** (`react_agent.py`):
   * Teaches: The classic ReAct loop (`Thought -> Action -> Observation -> Final Answer`), regular expression parsing of actions, and execution safety when running math calculators, weather modules, or Wikipedia lookups.
2. **👥 Multi-Agent Revision debate** (`multi_agent.py`):
   * Teaches: Agent collaboration. Swap prompts dynamically on a single LLM to run turn-taking exchanges between a Researcher/Writer and an Editorial Director.
3. **📋 Structured JSON Validator** (`structured_agent.py`):
   * Teaches: Schema enforcement. Directs the LLM to output valid JSON matching a schema, parses and validates values in Python, and handles automatic correction requests (self-correction loop) if validation fails.
4. **🗺️ Plan-and-Execute Agent** (`planning_agent.py`):
   * Teaches: Goal decomposition. Breaks a complex request into a checklist of sub-tasks, runs them sequentially, tracks state, and synthesizes findings into a unified report.
5. **📚 Document RAG Agent** (`rag_agent.py`):
   * Teaches: Retrieval-Augmented Generation. Implements text tokenization, bag-of-words counting, and a **pure-Python Cosine Similarity vector search** (no heavy external libraries or databases), context stuffing, and citation requirements.
6. **🗄️ SQLite Database (Text-to-SQL) Agent** (`db_agent.py`):
   * Teaches: Translating natural language to SQL. Connects to a local in-memory SQLite database, inspects schemas, runs SQL statements, and features a **self-healing loop** to fix invalid syntax using DB engine logs.
7. **🙋‍♂️ Human-in-the-Loop Approval Agent** (`hitl_agent.py`):
   * Teaches: Introducing human gates for sensitive actions. Pauses agent runs, pushes drafts to the front-end for human editing/approval, blocks the execution thread using async event queues, and resumes on input.

---

## 🛠️ Quick Start (Windows)

1. Double-click the **`run.bat`** file in the root directory.
   * This will check for Python, set up a local virtual environment (`.venv`), install all packages (`fastapi`, `uvicorn`, `openai`, `httpx`, `pydantic`), and boot the server.
2. Open your web browser and navigate to **`http://localhost:8000`**.
3. Pick any agent from the sidebar, select a preset prompt, and press **Run Agent**!

*Note: By default, the application runs in **Simulator Mode** (Mock LLM) so you can test all agent flows, study the step-by-step logs, and watch the matching code highlights instantly without setting up any API keys or local servers!*

---

## 🤖 Running with Local Offline LLMs

To run real, live agent workflows entirely on your machine offline, you can configure local engines:

### 1. Ollama Integration
1. Download and install [Ollama](https://ollama.com).
2. Download your preferred model using your terminal:
   ```bash
   ollama pull llama3
   ```
3. Ensure the Ollama server is running.
4. In the **Agent Academy Dashboard** (top right gear icon ⚙️):
   * Set **LLM Provider** to **Ollama (Local runner)**.
   * Verify the Base API URL is `http://localhost:11434/v1`.
   * Set **Ollama Model Name** to `llama3` (or the model you pulled).
   * Click **Save Configurations**.

### 2. LM Studio Integration
1. Download and open [LM Studio](https://lmstudio.ai).
2. Search and download a model (e.g. `meta-llama-3-8b-instruct` or `phi-3-mini`).
3. Navigate to the **Local Server** tab in the sidebar of LM Studio, select the loaded model, and click **Start Server**.
4. In the **Agent Academy Dashboard** (top right gear icon ⚙️):
   * Set **LLM Provider** to **LM Studio (Local server)**.
   * Verify the Base API URL is `http://localhost:1234/v1`.
   * Set **LM Studio Model Name** to match the model ID shown in LM Studio.
   * Click **Save Configurations**.

---

## 📂 Project Architecture

* **`backend/`**:
  * `main.py`: FastAPI server containing the SSE stream generator and approval queues.
  * `llm_provider.py`: Handles HTTP queries to Ollama, LM Studio, OpenAI, and Gemini. Contains the mock simulator.
  * `config.py`: Local configuration model.
  * `agents/`:
    * `base_agent.py`: Manages real-time log queues and Human-in-the-loop block triggers.
    * `*_agent.py`: Individual annotated agent definitions.
* **`frontend/`**:
  * `index.html`: Responsive panel-based visual layout.
  * `style.css`: Modern glassmorphic theme styling.
  * `app.js`: Connects to backend endpoints and handles line-highlighting in Code Academy.
