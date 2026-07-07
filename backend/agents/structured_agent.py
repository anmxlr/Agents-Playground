import json
import asyncio
from typing import Dict, Any
from backend.agents.base_agent import BaseAgent
from backend.llm_provider import call_llm_stream

# =====================================================================
# THE STRUCTURED OUTPUT & SELF-CORRECTION PATTERN
# =====================================================================
# Getting an LLM to reliably return formatted structured data (like JSON)
# is critical for APIs and backend integrations.
# This script demonstrates:
# 1. Formatting standard prompt instructions with a target JSON schema.
# 2. Enabling LLM JSON mode parameters.
# 3. Parsing and validating the generated JSON content.
# 4. Implementing a self-healing loop: if validation fails, we feed the
#    exact raw output and the validation error back to the LLM so it can fix it.

STRUCTURED_SYSTEM_PROMPT = """You are a precise data extractor. You must analyze the input and generate a output conforming to the requested schema.
Your response MUST be a single, valid JSON object. Do not include any explanation, markdown formatting blocks (like ```json), or surrounding text.
Start your response with '{' and end it with '}'."""

# Example validation schema (JSON Schema definition)
TARGET_SCHEMA = {
    "type": "object",
    "properties": {
        "recipe_name": {"type": "string"},
        "prep_time_minutes": {"type": "number"},
        "cook_time_minutes": {"type": "number"},
        "ingredients": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "quantity": {"type": "string"}
                },
                "required": ["name", "quantity"]
            }
        },
        "steps": {
            "type": "array",
            "items": {"type": "string"}
        }
    },
    "required": ["recipe_name", "prep_time_minutes", "cook_time_minutes", "ingredients", "steps"]
}

class StructuredOutputAgent(BaseAgent):
    """
    Guarantees JSON output structured according to a defined schema.
    Employs an automatic verification and feedback correction loop.
    """
    def __init__(self, event_queue: asyncio.Queue):
        super().__init__(event_queue)

    async def run(self, prompt: str) -> str:
        """
        Runs the Structured agent loop, allowing up to 3 correction retries.
        """
        await self.log_step("Initializing Structured Output Agent...", "struct_init") # [struct_init]

        # Formulate instruction prompt explaining schema requirements
        instructions = (
            f"Generate a recipe for '{prompt}' formatted strictly as JSON. "
            f"You must adhere to the following schema structure:\n"
            f"{json.dumps(TARGET_SCHEMA, indent=2)}\n\n"
            "Ensure prep_time_minutes and cook_time_minutes are numeric integers. "
            "Double-check that all key names are enclosed in double quotes."
        )

        attempts = 3
        current_prompt = instructions

        for attempt in range(attempts):
            await self.log_step(f"Retrieving JSON data from LLM (Attempt {attempt + 1}/{attempts})...", "struct_call_llm") # [struct_call_llm]
            
            # Streaming accumulation buffer
            generation_buffer = []
            async def token_handler(token: str):
                generation_buffer.append(token)
                # Stream the token and signal the UI to highlight the LLM block
                await self.send_token(token, "struct_call_llm") # [struct_call_llm]
            
            # Trigger streaming LLM call (enforcing JSON Mode in the headers)
            raw_response = await call_llm_stream(
                prompt=current_prompt,
                system_prompt=STRUCTURED_SYSTEM_PROMPT,
                json_mode=True, # Tells the API wrapper to configure JSON constraints
                stream_callback=token_handler
            ) # [struct_call_llm]

            await self.log_step("Validating generated JSON format...", "struct_validate") # [struct_validate]

            # Try parsing the raw text into a Python Dictionary
            try:
                # Clean up any potential markdown decorators (some LLMs add them anyway)
                cleaned_text = raw_response.strip()
                if cleaned_text.startswith("```"):
                    # Strip markdown blocks
                    cleaned_text = re.sub(r"^```[a-zA-Z]*\n", "", cleaned_text)
                    cleaned_text = re.sub(r"\n```$", "", cleaned_text)
                    cleaned_text = cleaned_text.strip()

                parsed_json = json.loads(cleaned_text) # [struct_validate]
                
                # Run manual key validation based on target schema requirements
                missing_keys = []
                for required_key in TARGET_SCHEMA["required"]:
                    if required_key not in parsed_json:
                        missing_keys.append(required_key)
                
                if missing_keys:
                    raise KeyError(f"JSON is missing required schema fields: {missing_keys}")
                
                # Validate data types
                if not isinstance(parsed_json.get("prep_time_minutes"), (int, float)):
                    raise TypeError("Field 'prep_time_minutes' must be a numeric value.")
                if not isinstance(parsed_json.get("cook_time_minutes"), (int, float)):
                    raise TypeError("Field 'cook_time_minutes' must be a numeric value.")
                if not isinstance(parsed_json.get("ingredients"), list):
                    raise TypeError("Field 'ingredients' must be an array.")
                if not isinstance(parsed_json.get("steps"), list):
                    raise TypeError("Field 'steps' must be an array.")

                # If we get here, validation passed! Return the formatted JSON string.
                await self.log_step("JSON structure successfully validated!", "struct_success") # [struct_success]
                return json.dumps(parsed_json, indent=2)

            except (json.JSONDecodeError, KeyError, TypeError) as e:
                error_message = str(e)
                await self.log_step(f"Validation FAILED: {error_message}", "struct_error_handler") # [struct_error_handler]
                
                # If we have retries remaining, we feed the error directly back to the LLM.
                # This is a self-correction prompt pattern.
                if attempt < attempts - 1:
                    await self.log_step("Initiating self-correction logic. Sending error logs back to LLM...", "struct_retry") # [struct_retry]
                    await asyncio.sleep(1.0) # Visual pause
                    
                    current_prompt = (
                        f"{instructions}\n\n"
                        f"Your previous attempt was:\n---\n{raw_response}\n---\n"
                        f"This attempt failed validation with the following error:\n"
                        f"Error: {error_message}\n\n"
                        "Please correct your formatting, resolve the validation issue, and output the fixed JSON object."
                    ) # [struct_retry]
                else:
                    # No retries left: raise error
                    final_err_msg = f"Failed to generate structured schema output after {attempts} attempts. Error: {error_message}"
                    await self.log_step(final_err_msg, "struct_error_handler") # [struct_error_handler]
                    return final_err_msg
