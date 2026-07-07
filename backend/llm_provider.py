import json
import asyncio
import httpx
from typing import Callable, Optional, Dict, Any, AsyncGenerator
from backend.config import get_settings

# =====================================================================
# UNIVERSAL LLM PROVIDER WRAPPER (EDUCATIONAL COMPONENT)
# =====================================================================
# This module demonstrates how to communicate with different LLM backends:
# 1. Ollama (local server running on http://localhost:11434)
# 2. LM Studio (local server running on http://localhost:1234)
# 3. OpenAI API (cloud API running on https://api.openai.com)
# 4. Gemini API (Google cloud API via OpenAI-compatible endpoints)
# 5. Mock Simulator (allows offline testing with no setups or keys)
#
# We use standard HTTP requests instead of heavy client libraries so you can
# see exactly what payload structure, headers, and endpoints are sent over the wire.

async def call_llm_stream(
    prompt: str,
    system_prompt: Optional[str] = None,
    json_mode: bool = False,
    stream_callback: Optional[Callable[[str], Any]] = None
) -> str:
    """
    Calls the configured LLM provider and streams the response token by token.
    
    Parameters:
        prompt: The main user instructions/input.
        system_prompt: Optional guidelines that define the AI's behavior/role.
        json_mode: If True, instructs the LLM to output valid JSON.
        stream_callback: An optional async function called with every new token.
        
    Returns:
        The full concatenated response string.
    """
    settings = get_settings()
    provider = settings.provider.lower()
    
    # If simulation mode is active, execute the simulated streaming responses.
    if provider == "simulator":
        return await _run_simulator(prompt, system_prompt, stream_callback)
    
    # Resolve the correct API base URL, model name, and authorization headers:
    base_url = ""
    model_name = ""
    headers = {
        "Content-Type": "application/json"
    }
    
    if provider == "ollama":
        base_url = settings.ollama_url
        model_name = settings.ollama_model
        # Ollama local doesn't require authentication headers, but uses OpenAI compatibility format on /v1
    elif provider == "lmstudio":
        base_url = settings.lmstudio_url
        model_name = settings.lmstudio_model
        # LM Studio is OpenAI compatible and doesn't require a real API key
    elif provider == "openai":
        base_url = settings.openai_url
        model_name = settings.openai_model
        if not settings.openai_api_key:
            raise ValueError("OpenAI API key is missing. Please set it in Settings.")
        headers["Authorization"] = f"Bearer {settings.openai_api_key}"
    elif provider == "gemini":
        base_url = settings.gemini_url
        model_name = settings.gemini_model
        if not settings.gemini_api_key:
            raise ValueError("Gemini API key is missing. Please set it in Settings.")
        # Google's Gemini supports OpenAI compatibility format:
        headers["Authorization"] = f"Bearer {settings.gemini_api_key}"
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
    
    # -------------------------------------------------------------
    # Constructing the Chat Completions Request Body
    # -------------------------------------------------------------
    # Most LLM servers use the standard OpenAI JSON payload layout.
    # We define the roles (system and user) and set key parameters.
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "stream": True # Enable streaming tokens
    }
    
    # JSON-Mode enforcement. Force the LLM to output valid JSON.
    # Note: Llama3/Mistral/GPT-4 support this, but require you to also mention "JSON" in the prompt text.
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
        
    full_response = []
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    
    # -------------------------------------------------------------
    # Streaming HTTP Request using HTTPX
    # -------------------------------------------------------------
    # We open an asynchronous HTTP streaming request.
    # Server-Sent Events (SSE) stream back lines starting with 'data: '.
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream("POST", endpoint, json=payload, headers=headers) as response:
                if response.status_code != 200:
                    error_text = await response.aread()
                    raise RuntimeError(f"LLM API Error (HTTP {response.status_code}): {error_text.decode('utf-8')}")
                
                # Read chunks of text as they arrive from the server
                async for line in response.iter_lines():
                    # Strip whitespace to check for content
                    line = line.strip()
                    if not line:
                        continue
                    
                    # SSE stream concludes with '[DONE]'
                    if line == "data: [DONE]":
                        break
                    
                    if line.startswith("data: "):
                        json_str = line[len("data: "):]
                        try:
                            data = json.loads(json_str)
                            # Extract the text token from the response structure
                            delta = data["choices"][0]["delta"]
                            token = delta.get("content", "")
                            if token:
                                full_response.append(token)
                                # If a streaming callback was passed, feed it the token
                                if stream_callback:
                                    if asyncio.iscoroutinefunction(stream_callback):
                                        await stream_callback(token)
                                    else:
                                        stream_callback(token)
                        except (KeyError, IndexError, json.JSONDecodeError):
                            # Skip lines that don't match the standard chat format (e.g. metadata)
                            continue
                            
    except httpx.RequestError as e:
        raise RuntimeError(f"Failed to connect to local/cloud LLM server at {endpoint}: {str(e)}")
        
    return "".join(full_response)

# =====================================================================
# SIMULATOR PROVIDER (OFFLINE MOCK MODE)
# =====================================================================
# These pre-written scripts emulate step-by-step outputs of our agents.
# This ensures a beautiful, responsive, zero-configuration first run.

async def _run_simulator(prompt: str, system_prompt: Optional[str], stream_callback: Optional[Callable]) -> str:
    """
    Detects the agent run based on the prompt content and generates realistic simulated tokens.
    """
    response_text = ""
    prompt_lower = prompt.lower()
    
    # 1. ReAct Agent Simulation
    if "thought:" in prompt_lower or "calculate" in prompt_lower or "react agent" in prompt_lower or "weather" in prompt_lower:
        response_text = (
            "Thought: The user wants to know the weather in Paris, France and then calculate a travel budget based on that. "
            "I need to call the weather tool to get the current temperature and conditions in Paris.\n"
            "Action: get_weather[Paris]\n"
            "Observation: [Tool result: 22°C, Sunny, Humidity 45%]\n"
            "Thought: The weather is 22°C and Sunny. Now, I need to compute the travel budget. "
            "The user asked to calculate 150 * 5 days + 200 flight costs. Let me call the calculator tool to do this math accurately.\n"
            "Action: calculator[150 * 5 + 200]\n"
            "Observation: [Tool result: 950]\n"
            "Thought: The math is done: 150 * 5 = 750, plus 200 is 950. I have the weather data (22°C, Sunny) and the total budget (950). "
            "I can now construct the final answer.\n"
            "Final Answer: The weather in Paris is currently 22°C and Sunny. Your total travel budget for 5 days (including flights) is $950."
        )
    
    # 2. Multi-Agent Loop Simulation
    elif "editor" in prompt_lower or "critic" in prompt_lower or "draft" in prompt_lower:
        # A debate/review loop
        response_text = (
            "**RESEARCHER DRAFT:**\n"
            "# The History of Artificial Intelligence\n"
            "Artificial Intelligence started in the 1950s. Alan Turing proposed the Turing Test. "
            "John McCarthy coined the term in 1956 at the Dartmouth Conference. Early systems were rule-based. "
            "Recently, Deep Learning has revolutionized the field.\n\n"
            "**EDITOR CRITIQUE:**\n"
            "Good start, but it lacks depth in the modern era. Please add a section on Transformers (2017) "
            "and Large Language Models (LLMs) which represents the modern boom, and clarify the transition from symbolics to neural networks.\n\n"
            "**RESEARCHER REVISED VERSION:**\n"
            "# The History of Artificial Intelligence\n"
            "Artificial Intelligence started in the 1950s. Alan Turing proposed the Turing Test. "
            "John McCarthy coined the term in 1956 at the Dartmouth Conference. Early systems used symbolic AI "
            "and rule-based systems (expert systems) to solve logic problems.\n\n"
            "The modern revolution began with neural networks. In 2017, the paper 'Attention Is All You Need' "
            "introduced the Transformer architecture. This paved the way for modern Large Language Models (LLMs) "
            "like GPT, Gemini, and Claude, shifting AI from strict logic programs to massive, scale-driven statistical models."
        )
        
    # 3. Structured Output Validation Simulation
    elif "json" in prompt_lower or "recipe" in prompt_lower or "schema" in prompt_lower:
        response_text = (
            "{\n"
            '  "recipe_name": "Dynamic Chocolate Souffle",\n'
            '  "prep_time_minutes": 15,\n'
            '  "cook_time_minutes": 20,\n'
            '  "ingredients": [\n'
            '    {"name": "Dark Chocolate (70%)", "quantity": "100g"},\n'
            '    {"name": "Unsalted Butter", "quantity": "30g"},\n'
            '    {"name": "Large Eggs", "quantity": "3 (separated)"},\n'
            '    {"name": "Granulated Sugar", "quantity": "50g"}\n'
            '  ],\n'
            '  "steps": [\n'
            '    "Melt chocolate and butter together in a heatproof bowl over simmering water.",\n'
            '    "Whisk egg yolks into the melted chocolate mixture until smooth.",\n'
            '    "Whip egg whites with sugar to stiff peaks, then gently fold into the chocolate.",\n'
            '    "Pour into buttered ramekins and bake at 190°C for 20 minutes until puffed."\n'
            '  ]\n'
            "}"
        )
        
    # 4. Plan-and-Execute Simulation
    elif "plan" in prompt_lower or "checklist" in prompt_lower:
        response_text = (
            "**PLAN:**\n"
            "1. Research historical data on Mars rover missions (Pathfinder, Spirit, Opportunity, Curiosity, Perseverance).\n"
            "2. Compare their lifespan, landing mechanism, and primary science goals.\n"
            "3. Synthesize findings into a comparative summary table.\n\n"
            "**EXECUTING STEP 1: Researching Mars Rover Missions...**\n"
            "- Pathfinder (1997): Demonstration of airbag landing, Sojourner micro-rover.\n"
            "- Spirit & Opportunity (2004): Airbag landing, searched for water evidence. Opportunity lasted 15 years.\n"
            "- Curiosity (2012) & Perseverance (2021): Sky crane landing, large nuclear-powered labs. Perseverance searches for biosignatures.\n\n"
            "**EXECUTING STEP 2: Comparing specs...**\n"
            "- Sojourner: 11.5 kg, 83 days lifespan, camera/spectrometer.\n"
            "- Curiosity: 899 kg, 11+ years (active), ChemCam, Drill.\n"
            "- Perseverance: 1025 kg, 3+ years (active), MOXIE, Ingenuity Helicopter.\n\n"
            "**EXECUTING STEP 3: Compiling final summary...**\n"
            "Final Answer:\n"
            "Here is the Mars Rover mission comparison:\n"
            "- **Sojourner (1997)**: Small rover, proved landing concept.\n"
            "- **Spirit/Opportunity (2004)**: Found chemical evidence of liquid water in Mars' past.\n"
            "- **Curiosity (2012)**: Explored Gale Crater, confirmed habitable environment.\n"
            "- **Perseverance (2021)**: Active in Jezero Crater caching core samples for future return missions."
        )
        
    # 5. RAG Simulation
    elif "rag" in prompt_lower or "context" in prompt_lower or "citation" in prompt_lower:
        response_text = (
            "Searching knowledge base for keywords... found 2 relevant paragraphs.\n"
            "Reading document: 'company_policy.md'\n"
            "Similarity Match 1: 'Employees are entitled to 20 days of paid annual leave...'\n"
            "Similarity Match 2: 'Sick leave requests exceeding 3 consecutive days require a medical certificate...'\n\n"
            "Formulating reply with citations:\n"
            "According to company policy, employees are granted **20 days of paid annual leave** per calendar year [Policy §3.1]. "
            "Regarding health issues, if you need to take sick leave for **more than 3 consecutive days**, you must submit "
            "a formal medical certificate from a qualified doctor to HR [Policy §4.5]."
        )
        
    # 6. Database / SQL Simulation
    elif "sql" in prompt_lower or "database" in prompt_lower or "select" in prompt_lower:
        response_text = (
            "Analyzing database schema... Found table: 'employees' (id, name, department, salary, hire_date).\n"
            "Formulating SQL query: SELECT name, salary FROM employees WHERE department = 'Engineering' ORDER BY salary DESC;\n"
            "Executing SQL on SQLite... Result rows:\n"
            "| Name   | Salary  |\n"
            "|--------|---------|\n"
            "| Alice  | 110,000 |\n"
            "| Charlie| 95,000  |\n"
            "| Dave   | 88,000  |\n\n"
            "Final Synthesis:\n"
            "The top earning engineers in the company are Alice ($110,000), Charlie ($95,000), and Dave ($88,000)."
        )
        
    # 7. Human in the Loop Simulation
    elif "human" in prompt_lower or "approval" in prompt_lower or "hitl" in prompt_lower:
        response_text = (
            "Step 1: Drafting the sensitive marketing announcement...\n"
            "Draft: 'Dear valued customer, we are excited to announce a 10% discount on your next subscription! Use code DYNAMIC10.'\n\n"
            "Step 2: PAUSING FOR HUMAN APPROVAL.\n"
            "Action Required: Please review the discount draft. You can approve it, cancel the action, or modify the discount percentage.\n"
            "---[PENDING_APPROVAL]---\n"
            "Action: send_discount_email[10%, Code: DYNAMIC10]\n"
            "------------------------\n"
            "User provided input: 'APPROVED - change discount to 15% and code to DYNAMIC15'\n\n"
            "Resuming execution with user parameters...\n"
            "Updated Draft: 'Dear valued customer, we are excited to announce a 15% discount on your next subscription! Use code DYNAMIC15.'\n"
            "Step 3: Committing email dispatch queue... [Done].\n"
            "Final Answer: The marketing announcement was successfully revised to 15% and the email queue has been committed to the database."
        )
        
    else:
        # Generic simulation fallback
        response_text = (
            f"Hello! This is the Agent Academy simulator. You asked: '{prompt}'.\n"
            "If you'd like to use a real LLM, click the Settings gear icon in the top right "
            "and choose 'Ollama', 'LM Studio', or 'OpenAI' to connect a live model!"
        )

    # Stream out the text token-by-token (simulate typing)
    # We split by spaces to make it feel natural (word-by-word streaming)
    words = response_text.split(" ")
    for i, word in enumerate(words):
        token = word + (" " if i < len(words) - 1 else "")
        if stream_callback:
            if asyncio.iscoroutinefunction(stream_callback):
                await stream_callback(token)
            else:
                stream_callback(token)
        # Small delay to mimic model thinking speed
        await asyncio.sleep(0.015)
        
    return response_text
