// =====================================================================
// AGENT ACADEMY FRONTEND INTERACTIVE LOGIC (app.js)
// =====================================================================
// This module manages user interaction, settings toggles, live SSE
// streaming logs, and visual code tracing.
// It maps live agent execution steps back to line numbers/regex matching patterns in the code block.

// -------------------------------------------------------------
// DOM ELEMENT REFERENCES
// -------------------------------------------------------------
const DOM = {
    agentCards: document.querySelectorAll('.agent-card'),
    activeAgentTitle: document.getElementById('active-agent-title'),
    consoleStatus: document.getElementById('console-status'),
    agentDescription: document.getElementById('agent-description'),
    presetTagsContainer: document.getElementById('preset-tags-container'),
    agentInputPrompt: document.getElementById('agent-input-prompt'),
    runAgentBtn: document.getElementById('run-agent-btn'),
    terminalLog: document.getElementById('terminal-output-log'),
    
    // Code Visualizer tabs
    tabAgent: document.getElementById('tab-agent-file'),
    tabBase: document.getElementById('tab-base-file'),
    tabLlm: document.getElementById('tab-llm-file'),
    codeContent: document.getElementById('code-content-block'),
    codeScroll: document.getElementById('code-scroll-container'),
    
    // Settings Drawer
    settingsBtn: document.getElementById('settings-toggle-btn'),
    settingsCloseBtn: document.getElementById('settings-close-btn'),
    settingsDrawer: document.getElementById('settings-drawer'),
    settingsForm: document.getElementById('settings-form'),
    settingsProvider: document.getElementById('settings-provider'),
    settingsSaveBtn: document.getElementById('settings-save-btn'),
    activeProviderBadge: document.getElementById('active-provider-badge')
};

// -------------------------------------------------------------
// AGENT METADATA & PRESET PROMPTS (EDUCATIONAL DICTIONARIES)
// -------------------------------------------------------------
const AGENT_META = {
    react: {
        title: "ReAct (Reason + Action) Agent",
        description: "Implements a Reasoning-Action loop. Given a question, the agent writes a Thought explaining its strategy, performs an Action (calls an external tool), observes the output, and iterates. It uses regex parsing to extract tool calls from its generated thoughts.",
        presets: [
            "Calculate 150 * 5 + 200 and get weather in Paris",
            "What is the weather in Tokyo and tell me about Schrodinger's Cat",
            "Calculate (3500 / 7) - 120"
        ]
    },
    multi: {
        title: "Multi-Agent Writer/Editor System",
        description: "Demonstrates agent collaboration. One agent acts as a Researcher/Writer to draft an article, while another acts as an Editor/Critic to review and suggest changes. The Writer then revises the content. It shows how specialized personas work together to produce higher quality outputs.",
        presets: [
            "Write a brief summary of the history of Artificial Intelligence",
            "Explain the concept of Climate Change to a general audience",
            "Write an explanation of Schrodinger's Cat in physics"
        ]
    },
    structured: {
        title: "Structured JSON Output Agent",
        description: "Enforces structured outputs (like JSON matching a target schema) from the LLM. It validates the output, and if it fails (due to parse errors or missing fields), it launches a self-correction loop, sending the validation errors back to the LLM to fix itself.",
        presets: [
            "Write a recipe for chocolate souffle",
            "Create a recipe for chicken tikka masala",
            "Write a recipe for classic Italian lasagna"
        ]
    },
    planning: {
        title: "Plan-and-Execute Agent",
        description: "Decomposes complex goals into structured sub-tasks. The Planner first generates a numbered task list, the Executor completes each item in sequence (accumulating context along the way), and the Synthesizer compiles a unified final report.",
        presets: [
            "Compare Mars rover missions: Pathfinder, Curiosity, Perseverance",
            "Research Apollo 11 moon landing history and specs",
            "Plan and summarize details for Schrodinger's Cat concept"
        ]
    },
    rag: {
        title: "Retrieval-Augmented Generation (RAG) Agent",
        description: "Connects LLMs to a custom knowledge base. In this educational sandbox, we execute a vector search in pure Python using word counts and Cosine Similarity, inject the matching text paragraphs directly into the prompt context, and instruct the LLM to cite its sources.",
        presets: [
            "What is the company policy for domestic flight bookings?",
            "How many days of paid annual leave do employees get?",
            "What are the requirements for setting up company passwords?",
            "Do I need HR medical certificates for 5 sick leave days?"
        ]
    },
    db: {
        title: "SQLite Database (Text-to-SQL) Agent",
        description: "Translates natural language into database queries. It inspects an in-memory SQLite table schema, generates SQL, executes it, and heals itself automatically if the database throws syntax or schema errors, returning a clean data synthesis.",
        presets: [
            "Who are the top earning engineers and what are their salaries?",
            "List all employees in the Marketing department hired after 2020",
            "What is the average salary in the company?",
            "Give me the names and salaries of HR department staff"
        ]
    },
    hitl: {
        title: "Human-in-the-Loop (HITL) Approval Agent",
        description: "Introduces human gates for high-risk operations (such as communicating with customers or committing database writes). The agent drafts a message, pauses execution, requests supervisor approval/edits, and resumes processing only when approved.",
        presets: [
            "Draft a discount announcement code DYNAMIC10 for a 10% sale",
            "Draft a notification informing customers of a system maintenance window",
            "Draft a newsletter welcoming users to our new service"
        ]
    }
};

// -------------------------------------------------------------
// APP STATE MANAGER
// -------------------------------------------------------------
let state = {
    selectedAgent: 'react',      // Active sidebar choice
    activeFileTab: 'agent',      // Currently viewed code file tab ('agent', 'base', 'llm')
    currentRunId: null,          // Unique execution ID
    isRunning: false,            // Execution status
    activeEventSource: null,     // Active EventSource connection
    codeBuffer: {}               // Cached files source code
};

// -------------------------------------------------------------
// INITIALIZATION
// -------------------------------------------------------------
document.addEventListener('DOMContentLoaded', () => {
    bindEvents();
    loadAgentTab(state.selectedAgent);
    loadSettings();
});

// -------------------------------------------------------------
// EVENT BINDINGS
// -------------------------------------------------------------
function bindEvents() {
    // 1. Agent sidebar tabs
    DOM.agentCards.forEach(card => {
        card.addEventListener('click', () => {
            if (state.isRunning) return; // Prevent switching while agent runs
            DOM.agentCards.forEach(c => c.classList.remove('active'));
            card.classList.add('active');
            state.selectedAgent = card.getAttribute('data-agent');
            loadAgentTab(state.selectedAgent);
        });
    });

    // 2. Play controls
    DOM.runAgentBtn.addEventListener('click', triggerAgentRun);
    
    DOM.agentInputPrompt.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') triggerAgentRun();
    });

    // 3. Settings Modal Toggle
    DOM.settingsBtn.addEventListener('click', () => {
        DOM.settingsDrawer.classList.add('open');
    });
    DOM.settingsCloseBtn.addEventListener('click', () => {
        DOM.settingsDrawer.classList.remove('open');
    });
    // Close on overlay clicking
    DOM.settingsDrawer.addEventListener('click', (e) => {
        if (e.target === DOM.settingsDrawer) DOM.settingsDrawer.classList.remove('open');
    });

    // Change provider fields dynamically inside settings drawer
    DOM.settingsProvider.addEventListener('change', toggleSettingsFields);
    DOM.settingsSaveBtn.addEventListener('click', saveSettings);

    // 4. Code Viewer Tabs
    DOM.tabAgent.addEventListener('click', () => switchCodeTab('agent'));
    DOM.tabBase.addEventListener('click', () => switchCodeTab('base'));
    DOM.tabLlm.addEventListener('click', () => switchCodeTab('llm'));
}

// -------------------------------------------------------------
// DYNAMIC UI UPDATE METHODS
// -------------------------------------------------------------

function loadAgentTab(agentType) {
    const meta = AGENT_META[agentType];
    DOM.activeAgentTitle.textContent = `${meta.title} Console`;
    DOM.agentDescription.textContent = meta.description;
    DOM.tabAgent.textContent = `${agentType}_agent.py`;
    
    // Set preset buttons
    DOM.presetTagsContainer.innerHTML = '';
    meta.presets.forEach(text => {
        const btn = document.createElement('button');
        btn.className = 'tag-btn';
        btn.textContent = text.length > 40 ? text.slice(0, 37) + '...' : text;
        btn.title = text;
        btn.addEventListener('click', () => {
            if (!state.isRunning) DOM.agentInputPrompt.value = text;
        });
        DOM.presetTagsContainer.appendChild(btn);
    });
    
    // Set default prompt value from first preset
    DOM.agentInputPrompt.value = meta.presets[0];
    
    // Reload source code for this agent
    fetchCode(agentType);
}

function toggleSettingsFields() {
    const provider = DOM.settingsProvider.value;
    document.querySelectorAll('.provider-fields').forEach(div => div.style.display = 'none');
    
    const targetDiv = document.getElementById(`fields-${provider}`);
    if (targetDiv) targetDiv.style.display = 'flex';
}

// -------------------------------------------------------------
// CODE HIGHLIGHTING & SCROLL MANAGEMENT
// -------------------------------------------------------------

function switchCodeTab(tabType) {
    DOM.tabAgent.classList.remove('active');
    DOM.tabBase.classList.remove('active');
    DOM.tabLlm.classList.remove('active');
    
    if (tabType === 'agent') DOM.tabAgent.classList.add('active');
    else if (tabType === 'base') DOM.tabBase.classList.add('active');
    else if (tabType === 'llm') DOM.tabLlm.classList.add('active');
    
    state.activeFileTab = tabType;
    renderCode();
}

async function fetchCode(agentType) {
    try {
        const res = await fetch(`/api/agent-code?agent_type=${agentType}`);
        const data = await res.json();
        state.codeBuffer['agent'] = data.code;
        
        // Pre-fetch base and llm if not cached
        if (!state.codeBuffer['base']) {
            const baseRes = await fetch(`/api/agent-code?agent_type=base`);
            const baseData = await baseRes.json();
            state.codeBuffer['base'] = baseData.code;
        }
        if (!state.codeBuffer['llm']) {
            const llmRes = await fetch(`/api/agent-code?agent_type=llm`);
            const llmData = await llmRes.json();
            state.codeBuffer['llm'] = llmData.code;
        }
        
        renderCode();
    } catch (e) {
        DOM.codeContent.textContent = "Error loading source code: " + e;
    }
}

function renderCode(highlightKeyword = null) {
    const rawCode = state.codeBuffer[state.activeFileTab];
    if (!rawCode) return;
    
    // Clean and split lines
    const lines = rawCode.split('\n');
    let highlightedHtml = '';
    let scrollToIndex = -1;

    for (let i = 0; i < lines.length; i++) {
        const lineNumber = i + 1;
        const lineContent = escapeHtml(lines[i]);
        
        // Check if this line matches the keyword highlight trigger.
        // We look for comments containing the target keyword e.g. '# [react_call_llm]'
        let isHighlighted = false;
        if (highlightKeyword && lines[i].includes(`[${highlightKeyword}]`)) {
            isHighlighted = true;
            scrollToIndex = i;
        }
        
        if (isHighlighted) {
            highlightedHtml += `<span class="highlight-line">${lineContent}</span>\n`;
        } else {
            highlightedHtml += `<span>${lineContent}</span>\n`;
        }
    }
    
    DOM.codeContent.innerHTML = highlightedHtml;
    
    // Auto-scroll the code window to focus on the active execution line
    if (scrollToIndex !== -1) {
        const codeLines = DOM.codeContent.querySelectorAll('span');
        if (codeLines[scrollToIndex]) {
            codeLines[scrollToIndex].scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
    }
}

function escapeHtml(text) {
    return text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

// -------------------------------------------------------------
// SETTINGS REST CLIENT
// -------------------------------------------------------------
async function loadSettings() {
    try {
        const res = await fetch('/api/settings');
        const settings = await res.json();
        
        // Bind settings drawer inputs
        DOM.settingsProvider.value = settings.provider;
        
        document.getElementById('settings-ollama-url').value = settings.ollama_url;
        document.getElementById('settings-ollama-model').value = settings.ollama_model;
        document.getElementById('settings-lmstudio-url').value = settings.lmstudio_url;
        document.getElementById('settings-lmstudio-model').value = settings.lmstudio_model;
        document.getElementById('settings-openai-url').value = settings.openai_url;
        document.getElementById('settings-openai-key').value = settings.openai_api_key;
        document.getElementById('settings-openai-model').value = settings.openai_model;
        document.getElementById('settings-gemini-url').value = settings.gemini_url;
        document.getElementById('settings-gemini-key').value = settings.gemini_api_key;
        document.getElementById('settings-gemini-model').value = settings.gemini_model;
        
        DOM.activeProviderBadge.textContent = `Mode: ${settings.provider}`;
        toggleSettingsFields();
    } catch (e) {
        console.error("Failed to load settings: ", e);
    }
}

async function saveSettings() {
    const payload = {
        provider: DOM.settingsProvider.value,
        ollama_url: document.getElementById('settings-ollama-url').value,
        ollama_model: document.getElementById('settings-ollama-model').value,
        lmstudio_url: document.getElementById('settings-lmstudio-url').value,
        lmstudio_model: document.getElementById('settings-lmstudio-model').value,
        openai_url: document.getElementById('settings-openai-url').value,
        openai_api_key: document.getElementById('settings-openai-key').value,
        openai_model: document.getElementById('settings-openai-model').value,
        gemini_url: document.getElementById('settings-gemini-url').value,
        gemini_api_key: document.getElementById('settings-gemini-key').value,
        gemini_model: document.getElementById('settings-gemini-model').value,
        temperature: parseFloat(document.getElementById('settings-temperature').value),
        max_tokens: parseInt(document.getElementById('settings-max-tokens').value)
    };
    
    try {
        const res = await fetch('/api/settings', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const result = await res.json();
        
        DOM.activeProviderBadge.textContent = `Mode: ${payload.provider}`;
        DOM.settingsDrawer.classList.remove('open');
        appendLogCard("system", "LOG", `Settings saved successfully. Running on [${payload.provider.toUpperCase()}].`);
    } catch (e) {
        alert("Failed to save settings: " + e);
    }
}

// -------------------------------------------------------------
// AGENT RUN ENGINE (SSE CONNECTIONS)
// -------------------------------------------------------------
function triggerAgentRun() {
    if (state.isRunning) return;
    
    const prompt = DOM.agentInputPrompt.value.trim();
    if (!prompt) {
        alert("Please enter a question or instruction prompt.");
        return;
    }
    
    // Set UI state
    state.isRunning = true;
    state.currentRunId = "run_" + Math.random().toString(36).substring(2, 11);
    
    DOM.consoleStatus.className = "status-indicator running";
    DOM.consoleStatus.textContent = "Status: Running";
    DOM.runAgentBtn.disabled = true;
    DOM.runAgentBtn.classList.remove('glow-btn');
    DOM.runAgentBtn.style.background = 'rgba(255,255,255,0.05)';
    DOM.runAgentBtn.style.color = 'var(--text-muted)';
    
    // Clear terminal and prepare console container
    DOM.terminalLog.innerHTML = `<div class="term-log card-header-term">> Initializing agent execution stream...</div>`;
    
    // Build query URL
    const sseUrl = `/api/run-agent?run_id=${state.currentRunId}&agent_type=${state.selectedAgent}&prompt=${encodeURIComponent(prompt)}`;
    
    // Establishes real-time connection using HTML5 Server-Sent Events
    state.activeEventSource = new EventSource(sseUrl);
    
    // We maintain a reference to the active stream token element so we can append text to it continuously
    let activeTokenStreamContainer = null;
    
    state.activeEventSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        const codeStep = data.code_step;
        
        // Trigger code highlighting visual
        if (codeStep) {
            // Automatically switch tabs based on step triggers
            if (codeStep.startsWith('react_') || codeStep.startsWith('writer_') || codeStep.startsWith('editor_') || codeStep.startsWith('struct_') || codeStep.startsWith('plan_') || codeStep.startsWith('rag_') || codeStep.startsWith('db_') || codeStep.startsWith('hitl_')) {
                if (state.activeFileTab !== 'agent') switchCodeTab('agent');
            } else if (codeStep.startsWith('llm_')) {
                if (state.activeFileTab !== 'llm') switchCodeTab('llm');
            }
            renderCode(codeStep);
        }
        
        // Route event outputs
        switch (data.type) {
            case "log":
                // Close token container if open
                activeTokenStreamContainer = null;
                appendLogCard("log", "SYSTEM LOGGER", data.content);
                break;
                
            case "thought":
                activeTokenStreamContainer = null;
                appendLogCard("thought", "AGENT THOUGHT", data.content);
                break;
                
            case "tool_start":
                activeTokenStreamContainer = null;
                appendLogCard("tool", "TOOL INITIATED", `Calling tool [${data.content.name}] with inputs: '${data.content.args}'`);
                break;
                
            case "tool_end":
                activeTokenStreamContainer = null;
                appendLogCard("tool", "TOOL COMPLETED", `Tool [${data.content.name}] returned observation: \n${data.content.result}`);
                break;
                
            case "token":
                // Capture typing stream
                if (!activeTokenStreamContainer) {
                    activeTokenStreamContainer = createStreamCard("GENERATING RESPONSE");
                }
                activeTokenStreamContainer.textContent += data.content;
                DOM.terminalLog.scrollTop = DOM.terminalLog.scrollHeight;
                break;
                
            case "approval_required":
                activeTokenStreamContainer = null;
                DOM.consoleStatus.className = "status-indicator waiting";
                DOM.consoleStatus.textContent = "Status: Waiting Approval";
                appendApprovalCard(data.content.prompt, data.content.action);
                break;
                
            case "finished":
                // Conclude connection
                cleanupRun();
                appendLogCard("final", "FINAL REPORT SUMMARY", data.content);
                break;
                
            case "error":
                cleanupRun();
                appendLogCard("final", "EXECUTION CRASHED", `Error: ${data.content}`);
                break;
        }
    };
    
    state.activeEventSource.onerror = (e) => {
        console.error("SSE stream error", e);
        cleanupRun();
        appendLogCard("log", "SYSTEM ERROR", "SSE Connection closed by the host.");
    };
}

function cleanupRun() {
    if (state.activeEventSource) {
        state.activeEventSource.close();
        state.activeEventSource = null;
    }
    
    state.isRunning = false;
    DOM.consoleStatus.className = "status-indicator idle";
    DOM.consoleStatus.textContent = "Status: Idle";
    
    DOM.runAgentBtn.disabled = false;
    DOM.runAgentBtn.className = "glow-btn";
    DOM.runAgentBtn.style.background = '';
    DOM.runAgentBtn.style.color = '';
}

// -------------------------------------------------------------
// TERMINAL RENDERING UTILITIES
// -------------------------------------------------------------

function appendLogCard(styleClass, title, text) {
    const card = document.createElement('div');
    card.className = `terminal-card term-${styleClass}`;
    
    const header = document.createElement('div');
    header.className = 'card-header-term';
    
    let icon = "⚙️";
    if (styleClass === 'thought') icon = "🧠";
    else if (styleClass === 'tool') icon = "🔧";
    else if (styleClass === 'final') icon = "🎯";
    
    header.textContent = `${icon} ${title}`;
    
    const body = document.createElement('pre');
    body.style.whiteSpace = 'pre-wrap';
    body.style.fontFamily = 'inherit';
    body.textContent = text;
    
    card.appendChild(header);
    card.appendChild(body);
    
    DOM.terminalLog.appendChild(card);
    DOM.terminalLog.scrollTop = DOM.terminalLog.scrollHeight;
}

function createStreamCard(title) {
    const card = document.createElement('div');
    card.className = `terminal-card term-thought`;
    
    const header = document.createElement('div');
    header.className = 'card-header-term';
    header.textContent = `⚡ ${title}`;
    
    const tokenContainer = document.createElement('div');
    tokenContainer.className = 'stream-tokens-container';
    
    card.appendChild(header);
    card.appendChild(tokenContainer);
    
    DOM.terminalLog.appendChild(card);
    DOM.terminalLog.scrollTop = DOM.terminalLog.scrollHeight;
    
    return tokenContainer;
}

function appendApprovalCard(promptText, initialActionText) {
    const card = document.createElement('div');
    card.className = 'approval-card-ui';
    
    const title = document.createElement('div');
    title.className = 'approval-title';
    title.textContent = '🙋‍♂️ Supervisor Review Approval Needed';
    
    const prompt = document.createElement('div');
    prompt.className = 'approval-prompt';
    prompt.textContent = promptText;
    
    // Load a text-box containing the agent draft. The supervisor can modify it.
    const textEditor = document.createElement('textarea');
    textEditor.className = 'approval-editor';
    textEditor.value = initialActionText;
    
    const btnRow = document.createElement('div');
    btnRow.className = 'approval-btn-row';
    
    const approveBtn = document.createElement('button');
    approveBtn.className = 'approval-btn btn-approve';
    approveBtn.textContent = 'Approve & Submit';
    approveBtn.addEventListener('click', async () => {
        const approvedText = textEditor.value;
        card.remove(); // Clear approval form card
        
        DOM.consoleStatus.className = "status-indicator running";
        DOM.consoleStatus.textContent = "Status: Running";
        
        // Push user response payload back to FastAPI approval queue
        try {
            await fetch(`/api/approve?run_id=${state.currentRunId}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ user_input: approvedText })
            });
        } catch (e) {
            appendLogCard("log", "SYSTEM ERROR", "Failed to forward approval feedback: " + e);
        }
    });
    
    const cancelBtn = document.createElement('button');
    cancelBtn.className = 'approval-btn btn-cancel';
    cancelBtn.textContent = 'Reject Draft';
    cancelBtn.addEventListener('click', async () => {
        card.remove();
        DOM.consoleStatus.className = "status-indicator running";
        DOM.consoleStatus.textContent = "Status: Running";
        try {
            await fetch(`/api/approve?run_id=${state.currentRunId}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ user_input: "cancelled" })
            });
        } catch (e) {
            appendLogCard("log", "SYSTEM ERROR", "Failed to forward cancellation trigger: " + e);
        }
    });
    
    btnRow.appendChild(approveBtn);
    btnRow.appendChild(cancelBtn);
    
    card.appendChild(title);
    card.appendChild(prompt);
    card.appendChild(textEditor);
    card.appendChild(btnRow);
    
    DOM.terminalLog.appendChild(card);
    DOM.terminalLog.scrollTop = DOM.terminalLog.scrollHeight;
}
