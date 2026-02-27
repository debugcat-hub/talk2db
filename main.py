import requests
import sqlite3
import json
import re
import os
from typing import Any
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Multi-LLM Text-to-SQL + MCP Agent")

API_URL = "http://localhost:1234/v1/chat/completions"
DB_PATH = "../app_database.db"

# ============================================================
# MCP TOOL DEFINITIONS
# ============================================================

MCP_TOOLS = {
    "create_db": {
        "description": "Create a new SQLite database and run schema SQL to set up tables.",
        "parameters": ["schema_sql: str"]
    },
    "execute_query": {
        "description": "Execute any SQL query (SELECT, INSERT, UPDATE, DELETE) on the database.",
        "parameters": ["sql: str"]
    },
    "list_tables": {
        "description": "List all tables in the current database.",
        "parameters": []
    },
    "describe_table": {
        "description": "Show the schema/columns of a specific table.",
        "parameters": ["table_name: str"]
    },
    "drop_table": {
        "description": "Drop a table from the database.",
        "parameters": ["table_name: str"]
    },
    "insert_row": {
        "description": "Insert a row into a table using a dict of column:value pairs.",
        "parameters": ["table_name: str", "data: dict"]
    },
    "delete_rows": {
        "description": "Delete rows from a table using a WHERE clause.",
        "parameters": ["table_name: str", "where_clause: str"]
    },
    "update_rows": {
        "description": "Update rows in a table using SET and WHERE clauses.",
        "parameters": ["table_name: str", "set_clause: str", "where_clause: str"]
    },
}

# ============================================================
# MCP TOOL IMPLEMENTATIONS
# ============================================================

def create_db(schema_sql: str) -> dict:
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.executescript(schema_sql)
        conn.commit()
        conn.close()
        with open("../generated_schema.sql", "w", encoding="utf-8") as f:
            f.write(schema_sql)
        return {"status": "success", "message": f"Database created at '{DB_PATH}' with provided schema."}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def execute_query(sql: str) -> dict:
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(sql)
        if sql.strip().upper().startswith("SELECT"):
            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
            conn.close()
            return {"status": "success", "columns": columns, "rows": rows, "count": len(rows)}
        else:
            conn.commit()
            affected = cursor.rowcount
            conn.close()
            return {"status": "success", "rows_affected": affected}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def list_tables() -> dict:
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]
        conn.close()
        return {"status": "success", "tables": tables}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def describe_table(table_name: str) -> dict:
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(f"PRAGMA table_info({table_name})")
        columns = cursor.fetchall()
        conn.close()
        schema = [{"cid": c[0], "name": c[1], "type": c[2], "notnull": c[3], "default": c[4], "pk": c[5]} for c in columns]
        return {"status": "success", "table": table_name, "columns": schema}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def drop_table(table_name: str) -> dict:
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(f"DROP TABLE IF EXISTS {table_name}")
        conn.commit()
        conn.close()
        return {"status": "success", "message": f"Table '{table_name}' dropped."}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def insert_row(table_name: str, data: dict) -> dict:
    try:
        cols = ", ".join(data.keys())
        placeholders = ", ".join(["?" for _ in data])
        values = list(data.values())
        sql = f"INSERT INTO {table_name} ({cols}) VALUES ({placeholders})"
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(sql, values)
        conn.commit()
        last_id = cursor.lastrowid
        conn.close()
        return {"status": "success", "inserted_id": last_id}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def delete_rows(table_name: str, where_clause: str) -> dict:
    try:
        sql = f"DELETE FROM {table_name} WHERE {where_clause}"
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(sql)
        conn.commit()
        affected = cursor.rowcount
        conn.close()
        return {"status": "success", "rows_deleted": affected}
    except Exception as e:
        return {"status": "error", "message": str(e)}


def update_rows(table_name: str, set_clause: str, where_clause: str) -> dict:
    try:
        sql = f"UPDATE {table_name} SET {set_clause} WHERE {where_clause}"
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(sql)
        conn.commit()
        affected = cursor.rowcount
        conn.close()
        return {"status": "success", "rows_updated": affected}
    except Exception as e:
        return {"status": "error", "message": str(e)}


MCP_REGISTRY = {
    "create_db": create_db,
    "execute_query": execute_query,
    "list_tables": list_tables,
    "describe_table": describe_table,
    "drop_table": drop_table,
    "insert_row": insert_row,
    "delete_rows": delete_rows,
    "update_rows": update_rows,
}

def dispatch_tool(tool_name: str, params: dict) -> dict:
    if tool_name not in MCP_REGISTRY:
        return {"status": "error", "message": f"Unknown tool: {tool_name}"}
    return MCP_REGISTRY[tool_name](**params)

# ============================================================
# MCP AGENT
# ============================================================

def parse_all_tool_calls(content: str) -> list[dict]:
    """
    Extract all JSON objects from a model response that may contain
    multiple JSON objects separated by whitespace/newlines.
    """
    tool_calls = []
    decoder = json.JSONDecoder()
    idx = 0
    content = content.strip()

    while idx < len(content):
        # Skip whitespace between JSON objects
        while idx < len(content) and content[idx] in ' \t\n\r':
            idx += 1
        if idx >= len(content):
            break
        try:
            obj, offset = decoder.raw_decode(content, idx)
            tool_calls.append(obj)
            idx += offset - idx
        except json.JSONDecodeError:
            # Skip one character and try again (handles garbage between objects)
            idx += 1

    return tool_calls


def load_schema(path="generated_schema.sql"):
    if not os.path.exists(path):
        return "No schema loaded yet."
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def mcp_agent(user_request: str) -> dict:
    tools_description = json.dumps(MCP_TOOLS, indent=2)
    schema = load_schema()

    system_prompt = f"""
You are an MCP (Model Context Protocol) agent that controls a SQLite database.

IMPORTANT:
All SQL must be valid SQLite syntax.

Rules:
- Use INTEGER PRIMARY KEY AUTOINCREMENT for IDs
- Use TEXT instead of VARCHAR
- Do NOT use AUTO_INCREMENT
- SQLite does not support many MySQL features

Available tools:
{tools_description}

Current DB schema:
{schema}

Given a user request, decide which tool(s) to call and with what parameters.
You may respond with ONE or MORE JSON objects if multiple steps are needed.
Each JSON object must follow this format:

{{
  "tool": "<tool_name>",
  "params": {{"param": "value"}},
  "reasoning": "<brief explanation>"
}}

For execute_query → generate SQLite SQL
For create_db → generate full SQLite CREATE TABLE statements
"""

    payload = {
        "model": "mistralai/mistral-7b-instruct-v0.3",
        "messages": [
            {"role": "assistant", "content": system_prompt},
            {"role": "user", "content": user_request}
        ],
        "temperature": 0,
        "max_tokens": 512,
        "stream": False
    }

    response = requests.post(API_URL, json=payload)
    raw = response.json()
    content = raw["choices"][0]["message"]["content"].strip()

    # Parse all JSON tool calls from the response (handles multi-step responses)
    tool_calls = parse_all_tool_calls(content)

    if not tool_calls:
        return {"status": "error", "message": f"Could not parse MCP agent response:\n{content}"}

    # Execute each tool call in sequence
    results = []
    for tool_call in tool_calls:
        tool_name = tool_call.get("tool")
        params = tool_call.get("params", {})
        reasoning = tool_call.get("reasoning", "")

        if not tool_name:
            results.append({"status": "error", "message": "Tool name missing in response."})
            continue

        result = dispatch_tool(tool_name, params)
        result["_meta"] = {"tool": tool_name, "params": params, "reasoning": reasoning}
        results.append(result)

    # If only one tool was called, return its result directly (backwards compatible)
    if len(results) == 1:
        return results[0]

    # Multiple tools executed — return a combined summary
    all_ok = all(r.get("status") == "success" for r in results)
    return {
        "status": "success" if all_ok else "partial",
        "steps": len(results),
        "results": results,
        "_meta": {
            "tool": "multi-step",
            "reasoning": f"Executed {len(results)} tool calls in sequence."
        }
    }


# ============================================================
# TEXT-TO-SQL PIPELINE
# ============================================================

def generate_candidates(user_query, schema, k=3):
    candidates = []
    for _ in range(k):
        payload = {
            "model": "mistralai/mistral-7b-instruct-v0.3",
            "messages": [
                {
                    "role": "assistant",
                    "content": f"""You are a SQL generator.\n\nDatabase schema:\n{schema}\n\nGenerate ONE valid SQL query for the user request.\nReturn ONLY SQL without explanation."""
                },
                {"role": "user", "content": user_query}
            ],
            "temperature": 0.7,
            "max_tokens": 512,
            "stream": False
        }
        response = requests.post(API_URL, json=payload)
        result = response.json()
        sql = result["choices"][0]["message"]["content"].strip()
        candidates.append(sql)
    return candidates


def rank_queries(user_query, schema, candidates):
    formatted = "\n\n".join(f"Query {i+1}:\n{q}" for i, q in enumerate(candidates))
    payload = {
        "model": "sqlcoder-7b-2",
        "messages": [
            {
                "role": "system",
                "content": f"You are a SQL expert.\n\nDatabase schema:\n{schema}\n\nChoose the BEST SQL query for the user request.\nReturn ONLY the query number (e.g., 1 or 2 or 3)."
            },
            {
                "role": "user",
                "content": f"User request:\n{user_query}\n\nCandidates:\n{formatted}"
            }
        ],
        "temperature": 0,
        "max_tokens": 20
    }
    response = requests.post(API_URL, json=payload)
    result = response.json()
    content = result["choices"][0]["message"]["content"]
    match = re.search(r"\d+", content)
    if not match:
        raise Exception("Could not extract ranking number from response")
    return int(match.group()) - 1


def text_to_sql(user_query):
    schema = load_schema()
    candidates = generate_candidates(user_query, schema)
    best_idx = rank_queries(user_query, schema, candidates)
    return candidates[best_idx]


# ============================================================
# ROUTER
# ============================================================

def classify_intent(user_request: str) -> str:
    mcp_keywords = [
        "create", "drop", "insert", "add", "delete", "remove",
        "update", "change", "list tables", "describe", "show tables",
        "new database", "new table", "setup db"
    ]
    lower = user_request.lower()
    if any(kw in lower for kw in mcp_keywords):
        return "mcp"
    return "text2sql"


# ============================================================
# FASTAPI ROUTES
# ============================================================

class QueryRequest(BaseModel):
    message: str

class ExecuteSQLRequest(BaseModel):
    sql: str


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    with open("index.html", encoding="utf-8") as f:
         return f.read()


@app.post("/api/query")
async def handle_query(req: QueryRequest):
    try:
        intent = classify_intent(req.message)
        if intent == "mcp":
            result = mcp_agent(req.message)
            result["intent"] = "mcp"
        else:
            sql = text_to_sql(req.message)
            result = {"intent": "text2sql", "status": "sql_ready", "sql": sql}
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)


@app.post("/api/execute")
async def handle_execute(req: ExecuteSQLRequest):
    try:
        result = execute_query(req.sql)
        return JSONResponse(content=result)
    except Exception as e:
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)


@app.get("/api/tables")
async def get_tables():
    return JSONResponse(content=list_tables())


@app.get("/api/schema")
async def get_schema():
    return JSONResponse(content={"schema": load_schema()})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)