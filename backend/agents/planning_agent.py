import re
import asyncio
from backend.agents.base_agent import BaseAgent
from backend.llm_provider import call_llm_stream

# =====================================================================
# THE PLAN-AND-EXECUTE AGENT PATTERN
# =====================================================================
# For complex objectives, immediate generation can lead to poor quality.
# The Plan-and-Execute pattern splits the work:
# 1. Planner: Generates a step-by-step checklist of sub-tasks.
# 2. Executor: Iterates through each sub-task in sequence, executing
#    and gathering details.
# 3. Synthesizer: Combines all sub-task observations into a final cohesive answer.
#
# This teaches developers how to handle state tracking, task decomposition,
# and progressive context accumulation.

PLANNER_SYSTEM_PROMPT = """You are a strategic project manager. Break down the user's main goal into 3 concrete, sequential, numbered sub-tasks.
Format your output exactly like this:
1. First task description.
2. Second task description.
3. Third task description.

Output only these 3 numbered lines. Do not add intro or outro statements."""

EXECUTOR_SYSTEM_PROMPT = """You are an execution agent. Complete the specific sub-task assigned to you, using any context from previous tasks if necessary.
Be descriptive but concise (under 80 words)."""

SYNTHESIZER_SYSTEM_PROMPT = """You are a summary compiler. Read the list of executed sub-tasks and their findings, and compile them into a beautiful, cohesive final summary report."""

class PlanAndExecuteAgent(BaseAgent):
    """
    Decomposes a goal, tracks a task checklist, executes sub-tasks, and synthesizes findings.
    """
    def __init__(self, event_queue: asyncio.Queue):
        super().__init__(event_queue)

    async def run(self, prompt: str) -> str:
        """
        Executes the Plan-and-Execute workflow.
        """
        await self.log_step(f"Initializing Plan-and-Execute Agent for: '{prompt}'", "plan_init") # [plan_init]

        # -------------------------------------------------------------
        # STEP 1: CREATE THE PLAN
        # -------------------------------------------------------------
        await self.log_step("Planner Agent is generating task checklist...", "plan_create") # [plan_create]
        
        plan_buffer = []
        async def plan_token_handler(token: str):
            plan_buffer.append(token)
            await self.send_token(token, "plan_call_planner") # [plan_call_planner]

        raw_plan = await call_llm_stream(
            prompt=f"Goal: {prompt}",
            system_prompt=PLANNER_SYSTEM_PROMPT,
            stream_callback=plan_token_handler
        ) # [plan_call_planner]
        
        # Parse the plan into a list of individual tasks
        tasks = [line.strip() for line in raw_plan.strip().split("\n") if line.strip() and re.match(r"^\d+\.", line.strip())]
        if not tasks:
            # Fallback if parsing failed
            tasks = [f"1. Analyze target: {prompt}", "2. Execute detailed checks", "3. Finalize synthesis"]
            await self.log_step("Warning: Plan parsing failed, using default fallback task list.", "plan_create") # [plan_create]

        await self.log_step(f"Plan created with {len(tasks)} tasks: {tasks}", "plan_created") # [plan_created]
        await asyncio.sleep(1.0)

        # -------------------------------------------------------------
        # STEP 2: SEQUENTIAL TASK EXECUTION
        # -------------------------------------------------------------
        task_observations = []
        
        for index, task in enumerate(tasks):
            step_name = f"plan_exec_task_{index + 1}"
            await self.log_step(f"Executing checklist item {index + 1}: '{task}'", step_name) # [plan_exec_task]
            
            # Formulate instructions for the executor, providing the history of previous task observations
            executor_prompt = f"Main Goal: {prompt}\n\n"
            if task_observations:
                executor_prompt += "Previous findings:\n" + "\n".join(task_observations) + "\n\n"
            executor_prompt += f"Active Sub-Task: {task}\n\nPlease execute this sub-task."
            
            task_run_buffer = []
            async def executor_token_handler(token: str):
                task_run_buffer.append(token)
                await self.send_token(token, f"plan_call_executor_{index+1}") # [plan_call_executor]

            # Call LLM to execute this specific sub-task
            task_result = await call_llm_stream(
                prompt=executor_prompt,
                system_prompt=EXECUTOR_SYSTEM_PROMPT,
                stream_callback=executor_token_handler
            ) # [plan_call_executor]
            
            # Record the result
            record = f"- {task}: {task_result}"
            task_observations.append(record)
            
            await self.log_step(f"Finished step {index + 1}. Observation recorded.", step_name) # [plan_exec_task]
            await asyncio.sleep(1.0)

        # -------------------------------------------------------------
        # STEP 3: SYNTHESIZE FINDINGS INTO THE FINAL REPORT
        # -------------------------------------------------------------
        await self.log_step("Compiling and synthesizing all observations...", "plan_synthesize") # [plan_synthesize]
        
        synthesis_buffer = []
        async def synthesis_token_handler(token: str):
            synthesis_buffer.append(token)
            await self.send_token(token, "plan_call_synthesizer") # [plan_call_synthesizer]

        synthesis_prompt = (
            f"Main Goal: {prompt}\n\n"
            "Below is the checklist that was executed:\n" + "\n".join(tasks) + "\n\n"
            "Here are the findings from each step:\n" + "\n".join(task_observations) + "\n\n"
            "Please compile this data into a final comprehensive synthesis report."
        )

        final_report = await call_llm_stream(
            prompt=synthesis_prompt,
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            stream_callback=synthesis_token_handler
        ) # [plan_call_synthesizer]
        
        await self.log_step("Plan execution complete. Final report compiled.", "plan_finished") # [plan_finished]
        
        transcript = (
            f"### [Project Checklist]\n" + "\n".join(tasks) + "\n\n"
            f"### [Step-by-Step Executions]\n" + "\n\n".join(task_observations) + "\n\n"
            f"### [Consolidated Synthesis Report]\n{final_report}"
        )
        return transcript
