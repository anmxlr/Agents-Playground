import re
import sqlite3
import asyncio
from typing import Dict, List, Any, Tuple
from backend.agents.base_agent import BaseAgent
from backend.llm_provider import call_llm_stream

# =====================================================================
# THE DATABASE / TEXT-TO-SQL AGENT PATTERN
# =====================================================================
# Interacting with databases is one of the most powerful LLM capabilities.
# The core process is:
# 1. Discover: Retrieve table schemas and insert them into the system prompt.
# 2. Translate: LLM translates natural language into SQL.
# 3. Execute: Run SQL on the target database safely.
# 4. Self-Heal: If the database throws a syntax or schema error, pass the error
#    and the bad SQL back to the LLM to correct its query.
# 5. Synthesize: Translate row-sets back into a human-friendly explanation.

DB_SYSTEM_PROMPT = """You are a professional SQLite database administrator.
Based on the database schema provided, generate a single SQLite query to answer the user's question.

Your response MUST contain the SQL query wrapped inside a markdown code block, like this:
```sql
SELECT ...
```

Do not write explanations. Write only the SQL block."""

class DatabaseAgent(BaseAgent):
    """
    Translates natural language questions to SQL, queries SQLite, heals queries on error, and reports answers.
    """
    def __init__(self, event_queue: asyncio.Queue):
        super().__init__(event_queue)
        # Create an in-memory SQLite database
        self.conn = sqlite3.connect(":memory:")
        self._init_dummy_database()

    def _init_dummy_database(self):
        """Creates dummy tables and populates rows for the agent to query."""
        cursor = self.conn.cursor()
        
        # Create Employees Table
        cursor.execute("""
            CREATE TABLE employees (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                salary INTEGER NOT NULL,
                hire_date TEXT NOT NULL
            )
        """)
        
        # Insert Dummy Employees
        employees = [
            ("Alice Smith", "Engineering", 110000, "2021-03-15"),
            ("Bob Jones", "HR", 65000, "2020-08-01"),
            ("Charlie Brown", "Engineering", 95000, "2022-11-10"),
            ("Dave Miller", "Engineering", 88000, "2023-01-20"),
            ("Eva Davis", "Marketing", 72000, "2019-06-12"),
            ("Frank Wilson", "Marketing", 68000, "2021-10-05")
        ]
        cursor.executemany("INSERT INTO employees (name, department, salary, hire_date) VALUES (?, ?, ?, ?)", employees)
        self.conn.commit()

    def _get_schema_string(self) -> str:
        """Retrieves table layout definitions from SQLite catalog."""
        cursor = self.conn.cursor()
        # Query SQLite metadata catalogs for table structures
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table';")
        schemas = cursor.fetchall()
        return "\n".join([schema[0] for schema in schemas])

    async def run(self, prompt: str) -> str:
        """
        Translates instructions to SQL, executes against local DB, and auto-corrects on errors.
        """
        await self.log_step("Initializing Database Connection...", "db_init") # [db_init]
        
        # 1. Fetch Schema Definition
        schema_desc = self._get_schema_string()
        await self.log_step(f"Database schema loaded:\n{schema_desc}", "db_schema") # [db_schema]
        
        # Assemble schema details and constraints into system instructions
        system_prompt = (
            f"{DB_SYSTEM_PROMPT}\n\n"
            f"Here is the database schema:\n"
            f"=================================\n"
            f"{schema_desc}\n"
            f"=================================\n"
        )
        
        attempts = 3
        current_prompt = f"Question: {prompt}\nProvide the SQL query."
        
        for attempt in range(attempts):
            await self.log_step(f"Generating SQL query (Attempt {attempt+1}/{attempts})...", "db_call_llm") # [db_call_llm]
            
            # Stream generated SQL text
            sql_buffer = []
            async def token_handler(token: str):
                sql_buffer.append(token)
                await self.send_token(token, "db_call_llm") # [db_call_llm]
                
            raw_response = await call_llm_stream(
                prompt=current_prompt,
                system_prompt=system_prompt,
                stream_callback=token_handler
            ) # [db_call_llm]
            
            # Extract SQL query string from LLM output
            sql_query = self._extract_sql(raw_response) # [db_execute]
            await self.log_step(f"Parsed SQL Query: {sql_query}", "db_execute") # [db_execute]
            
            if not sql_query:
                # If LLM didn't format query in a code block, use raw output as a fallback
                sql_query = raw_response.strip()

            # 2. Execute SQL Query
            try:
                cursor = self.conn.cursor()
                await self.log_step(f"Running SQL query on SQLite database...", "db_execute") # [db_execute]
                cursor.execute(sql_query) # [db_execute]
                
                # Fetch query outputs
                columns = [description[0] for description in cursor.description]
                rows = cursor.fetchall()
                
                await self.log_step(f"SQL executed successfully! Returned {len(rows)} row(s).", "db_success") # [db_success]
                
                # Format tabular results for printing
                formatted_rows = [dict(zip(columns, row)) for row in rows]
                
                # 3. Synthesize final answer explanation
                await self.log_step("Synthesizing final answer card...", "db_synthesize") # [db_synthesize]
                
                synthesize_prompt = (
                    f"User Question: {prompt}\n"
                    f"SQL Executed: {sql_query}\n"
                    f"Database Row Results:\n{formatted_rows}\n\n"
                    "Please write a human-friendly final summary explaining these results in plain English."
                )
                
                synthesis_buffer = []
                async def synth_token_handler(token: str):
                    synthesis_buffer.append(token)
                    await self.send_token(token, "db_synthesize") # [db_synthesize]
                    
                explanation = await call_llm_stream(
                    prompt=synthesize_prompt,
                    system_prompt="You are a helpful business intelligence analyst. Summarize database rows into natural explanations.",
                    stream_callback=synth_token_handler
                ) # [db_synthesize]
                
                # Construct combined transcript for visual logs
                transcript = (
                    f"### [SQL Query Executed]\n```sql\n{sql_query}\n```\n\n"
                    f"### [Raw Database Rows]\n{formatted_rows}\n\n"
                    f"### [Synthesized Answer]\n{explanation}"
                )
                return transcript

            except sqlite3.Error as e:
                # 4. Self-Healing SQLite loop
                error_msg = str(e)
                await self.log_step(f"SQLite execution FAILED: {error_msg}", "db_heal") # [db_heal]
                
                if attempt < attempts - 1:
                    await self.log_step("Initiating self-healing SQL prompt...", "db_heal") # [db_heal]
                    await asyncio.sleep(1.0)
                    # Feed the failing query and the engine's error message back to the LLM to fix it
                    current_prompt = (
                        f"Question: {prompt}\n\n"
                        f"Your previous SQL query was:\n```sql\n{sql_query}\n```\n"
                        f"Executing this query failed with error: {error_msg}\n\n"
                        f"Please write a corrected SQL query that matches the schema and resolves this error."
                    ) # [db_heal]
                else:
                    final_err = f"Failed to execute SQL after {attempts} attempts. Final Error: {error_msg}"
                    await self.log_step(final_err, "db_heal") # [db_heal]
                    return final_err

    def _extract_sql(self, text: str) -> str:
        """Parses and extracts SQL string from markdown block."""
        # Find matches inside ```sql ... ```
        sql_match = re.search(r"```sql\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        if sql_match:
            return sql_match.group(1).strip()
        # Find matches inside generic ``` ... ```
        generic_match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
        if generic_match:
            return generic_match.group(1).strip()
        return text.strip()
