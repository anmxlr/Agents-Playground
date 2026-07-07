import re
import asyncio
from typing import Dict, Any, Callable
from backend.agents.base_agent import BaseAgent
from backend.llm_provider import call_llm_stream

# =====================================================================
# THE REACT (REASON + ACTION) AGENT PATTERN
# =====================================================================
# The ReAct framework combines reasoning (planning, thinking) with
# execution (calling tools). It operates in a strict loop:
# 1. Think: Figure out what to do based on the question and previous steps.
# 2. Act: Call a specific tool with relevant arguments.
# 3. Observe: Read the results returned by that tool.
# 4. Repeat: Continue until the final answer is solved.
#
# We define a system prompt that teaches the LLM how to format its thoughts
# and actions using a special syntax:
# Thought: [its reasoning]
# Action: [tool_name][arguments]
# Observation: [tool output]

REACT_SYSTEM_PROMPT = """You are a helpful assistant with access to tools. Solve the user's question step-by-step.
For each step, you must output a THOUGHT explaining your logic, and then EITHER an ACTION to call a tool OR a FINAL ANSWER if you are ready.

Your tools are:
1. calculator[expression]: Evaluates a simple mathematical expression. Example: calculator[150 * 5 + 200]
2. get_weather[city]: Retrieves current weather summary for a city. Example: get_weather[Paris]
3. wikipedia_search[query]: Searches for a summary of a topic. Example: wikipedia_search[Apollo 11]

Format your response EXACTLY like this:
Thought: <your reasoning here>
Action: <tool_name>[<arguments>]

Wait for the user to provide the 'Observation: [Tool result]' before you write your next Thought.

If you have solved the problem, output:
Thought: I have the final answer.
Final Answer: <your final answer here>

Begin!"""

class ReActAgent(BaseAgent):
    """
    Implements the ReAct reasoning loop.
    Coordinates tool execution and prompt histories.
    """
    def __init__(self, event_queue: asyncio.Queue):
        # Initialize BaseAgent to inherit streaming capabilities
        super().__init__(event_queue)
        # Register tools map
        self.tools: Dict[str, Callable[[str], str]] = {
            "calculator": self._tool_calculator,
            "get_weather": self._tool_get_weather,
            "wikipedia_search": self._tool_wikipedia_search
        }

    async def run(self, prompt: str) -> str:
        """
        Executes the ReAct loop.
        Loops up to 5 times to prevent infinite tool-calling loops.
        """
        await self.log_step(f"Starting ReAct Agent with prompt: '{prompt}'", "react_init") # [react_init]
        
        # We build a run history. We start with the user's initial question.
        history = f"Question: {prompt}\n"
        max_iterations = 5
        
        for iteration in range(max_iterations):
            step_name = f"react_step_{iteration + 1}"
            await self.log_step(f"--- Iteration {iteration + 1} of {max_iterations} ---", step_name)
            
            # Combine the initial system prompt instructions and the current history
            # which accumulates thoughts, actions, and observations.
            current_prompt = history + "\nWrite the next Thought and Action or Final Answer."
            
            # Keep track of the response generated during this specific step
            generation_buffer = []
            
            # We create an async callback to capture streaming tokens as they leave the LLM.
            # This allows the UI terminal to show typing animations in real time.
            async def token_handler(token: str):
                generation_buffer.append(token)
                # Stream the token and signal the UI to highlight the 'call_llm' block
                await self.send_token(token, "react_call_llm") # [react_call_llm]
            
            # Call the LLM (which will stream or route to simulator)
            await self.log_step("Querying LLM to decide next step...", "react_call_llm") # [react_call_llm]
            response = await call_llm_stream(
                prompt=current_prompt,
                system_prompt=REACT_SYSTEM_PROMPT,
                stream_callback=token_handler
            ) # [react_call_llm]
            
            # Add the LLM's generated thought/action text to the running history
            history += f"\n{response}"
            
            # -------------------------------------------------------------
            # Parsing the LLM Output
            # -------------------------------------------------------------
            # We parse the response to extract the agent's Thought, Action, or Final Answer.
            # We look for the pattern: Action: tool_name[arguments] or Final Answer: text
            
            # Check if final answer has been generated
            if "Final Answer:" in response:
                final_answer_match = re.search(r"Final Answer:\s*(.*)", response, re.DOTALL)
                if final_answer_match:
                    final_ans = final_answer_match.group(1).strip()
                    await self.log_thought(f"Found Final Answer! Resolving run.", "react_final") # [react_final]
                    return final_ans
            
            # Parse for an action matching: Action: tool_name[arguments]
            action_match = re.search(r"Action:\s*(\w+)\[(.*?)\]", response)
            if action_match:
                tool_name = action_match.group(1).strip()
                tool_arg = action_match.group(2).strip()
                
                await self.log_thought(f"LLM decided to call tool '{tool_name}' with argument: '{tool_arg}'", "react_parse_action") # [react_parse_action]
                
                # Check if tool is supported
                if tool_name in self.tools:
                    await self.log_tool_start(tool_name, tool_arg, "react_execute_tool") # [react_execute_tool]
                    
                    # Run the tool (these are fast local functions, but wrapped in try/except)
                    try:
                        # Call the tool function matching the name
                        tool_result = self.tools[tool_name](tool_arg) # [react_execute_tool]
                    except Exception as e:
                        tool_result = f"Error executing tool: {str(e)}"
                        
                    await self.log_tool_end(tool_name, tool_result, "react_execute_tool") # [react_execute_tool]
                    
                    # Append the tool result back into the history context so the LLM
                    # can observe it in the next iteration.
                    observation = f"\nObservation: [Tool result: {tool_result}]"
                    history += observation
                    await self.log_step(f"Observation loaded into context: {tool_result}", "react_loop_update") # [react_loop_update]
                else:
                    # If the LLM hallucinated a tool that doesn't exist, tell it.
                    observation = f"\nObservation: [Error: Tool '{tool_name}' is not available.]"
                    history += observation
                    await self.log_step(f"Error: Tool '{tool_name}' not found. Instructed LLM to select another tool.", "react_loop_update") # [react_loop_update]
            else:
                # If the LLM failed to output a formatted action or final answer,
                # we explicitly instruct it to conform.
                observation = "\nObservation: [Error: You must output either 'Action: tool_name[args]' or 'Final Answer: ...']"
                history += observation
                await self.log_step("Malformed LLM response. Requested formatting correction.", "react_loop_update") # [react_loop_update]
                
        # If we exceeded the maximum iterations without a final answer:
        timeout_msg = "ReAct agent failed to converge on a final answer within 5 steps."
        await self.log_step(timeout_msg, "react_final")
        return timeout_msg

    # =====================================================================
    # AGENT TOOLS IMPLEMENTATION
    # =====================================================================
    # Tools are standard python functions that the agent can call.
    # We must ensure they are robust and safe.

    def _tool_calculator(self, expression: str) -> str:
        """
        Evaluates a mathematical expression safely.
        """
        # Security check: Allow only numbers, operators, parenthesis, and spaces.
        # This prevents execution of malicious python code like __import__('os').system('...')
        clean_expr = re.sub(r"[^0-9+\-*/().\s]", "", expression)
        if clean_expr.strip() != expression.strip():
            return "Error: Calculator only accepts numbers and basic operators (+ - * / ( ))."
        try:
            # Safely evaluate the math string
            return str(eval(clean_expr, {"__builtins__": None}, {}))
        except Exception as e:
            return f"Error evaluating expression: {str(e)}"

    def _tool_get_weather(self, city: str) -> str:
        """
        Retrieves weather description for a given city (Mock data for educational purposes).
        """
        city_lower = city.strip().lower()
        weather_db = {
            "paris": "22°C, Sunny, Wind 12km/h, Humidity 45%",
            "new york": "18°C, Light Rain, Wind 20km/h, Humidity 80%",
            "tokyo": "26°C, Humid/Partly Cloudy, Wind 8km/h, Humidity 70%",
            "london": "15°C, Overcast, Wind 15km/h, Humidity 85%",
            "delhi": "38°C, Extremely Hot/Sunny, Wind 5km/h, Humidity 30%"
        }
        # Iterate and look for substring matches in city name
        for key, val in weather_db.items():
            if key in city_lower:
                return val
        # Default fallback weather
        return "20°C, Clear Sky, Wind 10km/h, Humidity 50%"

    def _tool_wikipedia_search(self, query: str) -> str:
        """
        Looks up a topic summary (Mock data representing Wikipedia summaries).
        """
        query_lower = query.strip().lower()
        wiki_db = {
            "apollo 11": "Apollo 11 was the American spaceflight that first landed humans on the Moon on July 20, 1969. Commander Neil Armstrong and Lunar Module Pilot Buzz Aldrin landed the Apollo Lunar Module Eagle.",
            "artificial intelligence": "Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to natural intelligence displayed by animals including humans. AI applications include advanced web search engines, recommendation systems, and generative LLMs.",
            "schrodinger's cat": "Schrödinger's cat is a thought experiment, sometimes described as a paradox, devised by Austrian physicist Erwin Schrödinger in 1935, illustrating the problem of the Copenhagen interpretation of quantum mechanics.",
            "climate change": "Climate change refers to long-term shifts in temperatures and weather patterns. These shifts may be natural, but since the 1800s, human activities have been the main driver of climate change, primarily due to burning fossil fuels."
        }
        for key, val in wiki_db.items():
            if key in query_lower:
                return val
        return f"Summary for '{query}': Topic exists in database, but summary matches are restricted to historical presets (e.g. Apollo 11, Schrödinger's Cat, Artificial Intelligence, Climate Change)."
