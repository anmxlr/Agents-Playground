import asyncio
from backend.agents.base_agent import BaseAgent
from backend.llm_provider import call_llm_stream

# =====================================================================
# THE MULTI-AGENT COLLABORATION PATTERN (WRITER/EDITOR DEBATE)
# =====================================================================
# In a multi-agent system, multiple AI entities with specialized personas
# work together to solve a task. This script demonstrates a classic
# Generator-Critic (Writer-Editor) flow:
# 1. Writer Agent: Given a topic, drafts a structured piece of writing.
# 2. Editor Agent: Critiques the draft for clarity, depth, and organization.
# 3. Writer Agent (Turn 2): Revises the writing based on the editor's feedback.
#
# Since we use a single underlying LLM (Ollama or OpenAI), we achieve this
# by changing the "System Prompt" on each call to force the model to switch
# its persona, and manually routing the text outputs between steps.

WRITER_SYSTEM_PROMPT = """You are a specialized Researcher and Writer. Your job is to draft clean, factual,
and structured articles on topics requested by the user. Keep your drafts informative but concise (under 200 words)."""

EDITOR_SYSTEM_PROMPT = """You are a strict, constructive Editorial Director. Your job is to read drafts,
highlight their weaknesses (e.g. lack of depth, poor flow, missed facts), and write 2-3 specific bullet points
of corrective feedback that the writer must address. Do not rewrite the article yourself; only provide feedback."""

class MultiAgentSystem(BaseAgent):
    """
    Manages the turn-based communication cycle between the Writer and Editor agents.
    """
    def __init__(self, event_queue: asyncio.Queue):
        # Pass the queue up to enable real-time SSE updates
        super().__init__(event_queue)

    async def run(self, prompt: str) -> str:
        """
        Executes the Writer-Editor cycle:
        Drafting -> Critiquing -> Revising.
        """
        await self.log_step(f"Initializing Multi-Agent System. Topic: '{prompt}'", "multi_init") # [multi_init]

        # -------------------------------------------------------------
        # STEP 1: WRITER DRAFTS INITIAL PIECE
        # -------------------------------------------------------------
        await self.log_step("Switching context to Writer Agent. Creating initial draft...", "writer_draft_start") # [writer_draft_start]
        
        draft_buffer = []
        async def writer_token_handler(token: str):
            draft_buffer.append(token)
            # Stream the Writer's tokens and signal the code highlight block
            await self.send_token(token, "writer_call_llm") # [writer_call_llm]

        # Call the LLM with the Writer persona
        initial_draft = await call_llm_stream(
            prompt=f"Draft a short article on: {prompt}",
            system_prompt=WRITER_SYSTEM_PROMPT,
            stream_callback=writer_token_handler
        ) # [writer_call_llm]
        await self.log_step("Writer completed initial draft.", "writer_draft_end") # [writer_draft_end]
        await asyncio.sleep(1.0) # Small pause for user readability in the UI

        # -------------------------------------------------------------
        # STEP 2: EDITOR CRITIQUES DRAFT
        # -------------------------------------------------------------
        await self.log_step("Switching context to Editor Agent. Reviewing draft...", "editor_review_start") # [editor_review_start]
        
        critique_buffer = []
        async def editor_token_handler(token: str):
            critique_buffer.append(token)
            # Stream the Editor's critique tokens
            await self.send_token(token, "editor_call_llm") # [editor_call_llm]

        # Prepare prompt for the editor containing the writer's draft
        editor_prompt = f"Please review the following draft and provide constructive critique:\n\n{initial_draft}"
        
        # Call the LLM with the Editor persona
        critique = await call_llm_stream(
            prompt=editor_prompt,
            system_prompt=EDITOR_SYSTEM_PROMPT,
            stream_callback=editor_token_handler
        ) # [editor_call_llm]
        await self.log_step("Editor completed critique.", "editor_review_end") # [editor_review_end]
        await asyncio.sleep(1.0) # Small pause for user readability in the UI

        # -------------------------------------------------------------
        # STEP 3: WRITER REVISES DRAFT BASED ON FEEDBACK
        # -------------------------------------------------------------
        await self.log_step("Switching context back to Writer. Revising draft...", "writer_revision_start") # [writer_revision_start]
        
        revision_buffer = []
        async def revision_token_handler(token: str):
            revision_buffer.append(token)
            # Stream the final revised tokens
            await self.send_token(token, "writer_revision_call") # [writer_revision_call]

        # Formulate instructions for revision, combining the original topic, the draft, and the editor's feedback
        revision_instructions = (
            f"You drafted an article on '{prompt}'.\n"
            f"Your initial draft was:\n---\n{initial_draft}\n---\n"
            f"The Editorial Director provided this critique:\n---\n{critique}\n---\n"
            "Please rewrite and improve the article, addressing all critique items. "
            "Output only your final revised article."
        )

        # Call the LLM with the Writer persona to finalize the article
        final_revision = await call_llm_stream(
            prompt=revision_instructions,
            system_prompt=WRITER_SYSTEM_PROMPT,
            stream_callback=revision_token_handler
        ) # [writer_revision_call]
        await self.log_step("Writer completed final revision. Article finalized.", "writer_revision_end") # [writer_revision_end]
        
        # We return the combined transcript of the collaboration so the frontend can display the full run
        summary = (
            f"### [Researcher Draft]\n{initial_draft}\n\n"
            f"### [Editor Critique]\n{critique}\n\n"
            f"### [Final Revised Article]\n{final_revision}"
        )
        return summary
