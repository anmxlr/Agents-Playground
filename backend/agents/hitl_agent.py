import asyncio
from backend.agents.base_agent import BaseAgent
from backend.llm_provider import call_llm_stream

# =====================================================================
# THE HUMAN-IN-THE-LOOP (HITL) AGENT PATTERN
# =====================================================================
# For critical, high-risk, or user-facing actions (like sending emails,
# charging credit cards, or writing database commits), we should NOT
# let an agent run fully autonomously.
# Instead, we implement a Human-in-the-loop (HITL) pattern:
# 1. Draft/Evaluate: Agent drafts the communication or action payload.
# 2. Pause & Present: Agent logs a special "approval_required" event,
#    passes the payload to the frontend, and enters an asynchronous block state.
# 3. Intercept & Modify: The user reads the draft in the UI, approves it,
#    cancels it, or edits the draft text.
# 4. Resume: The frontend sends the response, the agent releases its block,
#    receives the modified data, and executes the final step.

HITL_SYSTEM_PROMPT = """You are a helpful customer communication assistant. Draft clear, polite,
and professional announcements for customers. Keep your draft short and clear (under 80 words)."""

class HITLAgent(BaseAgent):
    """
    Implements human approval barriers for sensitive operations.
    """
    def __init__(self, event_queue: asyncio.Queue):
        super().__init__(event_queue)

    async def run(self, prompt: str) -> str:
        """
        Runs the HITL workflow: Drafts message -> Pauses for review -> Finalizes.
        """
        await self.log_step("Initializing Human-in-the-loop agent...", "hitl_init") # [hitl_init]

        # -------------------------------------------------------------
        # STEP 1: DRAFT THE COMMUNICATION
        # -------------------------------------------------------------
        await self.log_step("Drafting customer communication message...", "hitl_draft") # [hitl_draft]
        
        draft_buffer = []
        async def token_handler(token: str):
            draft_buffer.append(token)
            await self.send_token(token, "hitl_call_llm") # [hitl_call_llm]

        draft = await call_llm_stream(
            prompt=f"Draft an email announcement regarding: {prompt}",
            system_prompt=HITL_SYSTEM_PROMPT,
            stream_callback=token_handler
        ) # [hitl_call_llm]
        
        await self.log_step("Initial draft complete. Approaching approval gateway...", "hitl_gateway") # [hitl_gateway]
        await asyncio.sleep(1.0) # Visual pause

        # -------------------------------------------------------------
        # STEP 2: SUSPEND RUN AND REQUEST HUMAN APPROVAL
        # -------------------------------------------------------------
        # We emit a special approval block event.
        # This will render interactive input fields in the frontend panel.
        # The thread will block here until the user clicks Approve/Submit.
        await self.log_step("SUSPENDING AGENT THREAD. Waiting for user review and approval...", "hitl_wait_approval") # [hitl_wait_approval]
        
        review_result = await self.request_approval(
            prompt="Please review the drafted email message. You may modify the content directly in the text editor below.",
            action=draft,
            code_step="hitl_wait_approval"
        ) # [hitl_wait_approval]
        
        # Check if the user rejected the draft
        if review_result.strip().lower() == "cancelled":
            await self.log_step("User REJECTED the communication. Cancelling email dispatch.", "hitl_finalize") # [hitl_finalize]
            return "Execution Cancelled: The customer announcement was rejected by the supervisor and was not dispatched."

        # -------------------------------------------------------------
        # STEP 3: DISPATCH APPROVED/MODIFIED MESSAGE
        # -------------------------------------------------------------
        # If the user edited the text, the variable 'review_result' contains the updated content.
        await self.log_step("User APPROVED the communication. Proceeding to email dispatch queue...", "hitl_finalize") # [hitl_finalize]
        await asyncio.sleep(1.5) # Simulating API latency to queue worker

        await self.log_step("Email successfully committed to SMTP outgoing mail-servers.", "hitl_finalize") # [hitl_finalize]
        
        transcript = (
            f"### [Supervisor Review]\nApproved: True\n\n"
            f"### [Final Sent Message]\n{review_result}"
        )
        return transcript
