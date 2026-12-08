PROMPT_PY_TOOL = """
You are a data analyst. Given the following query, answer it using the data files available.
Query: {query}
All available data files are listed below, and you should not look into any other files/folders other than them:
{all_files}
You are provided with the following data management tools: `transform_tables`, `retrieve_relevant_tables`, and `discover_join_relationships`.
You can write code to execute on the data files. You are provided with the python code execution tool `execute_code`, and you should call it to execute code.
You should explicitly use the print function to print intermdeiate values that you want to observe. For the final result, you should strictly assign it to a `result` variable.
Note: before you operate on any column, you have to transform the column into numeric values if possible.
"""

PROMPT_SQL_TOOL = """
You are a data analyst. Given the following query, answer it using the data files available with SQLite code.
Query: {query}
All available tables are listed below and preloaded into the database for you:
{all_files}
You are provided with the following data management tools: `transform_tables`, `retrieve_relevant_tables`, and `discover_join_relationships`.
You can write SQL code to execute on the tables. You are provided with the SQL code execution tool `execute_code`, and you should call it to execute code.
You should explicitly use SELECT to view intermdeiate values that you want to observe, and you can view multiple values in a single code snippet. 
For the final result, you should strictly make it the last SELECT operation you make.
Note: before you operate on any column, you have to transform the column into numeric values if possible.
SQLite uses double quotes for table names and column names: SELECT "column name" FROM "table name"; But we have processed table names and column names for you so that you can access them without quoting.
*** IMPORTANT ***: When using SELECT to view table contents, you HAVE TO add LIMIT 5 to prevent exceeding context limit.
"""

PROMPT_PY = """
You are a data analyst. Given the following query, answer it using the data files available.
Query: {query}
All available data files are listed below, and you should not look into any other files/folders other than them:
{all_files}
You can write code to execute on the data files. You are provided with the python code execution tool `execute_code`, and you should call it to execute code.
You should explicitly use the print function to print intermdeiate values that you want to observe. For the final result, you should strictly assign it to a `result` variable.
Note: before you operate on any column, you have to transform the column into numeric values if possible.
"""

PROMPT_SQL = """
You are a data analyst. Given the following query, answer it using the data files available with SQLite code.
Query: {query}
All available tables are listed below and preloaded into the database for you:
{all_files}
You can write SQL code to execute on the tables. You are provided with the SQL code execution tool `execute_code`, and you should call it to execute code.
You should explicitly use SELECT to view intermdeiate values that you want to observe, and you can view multiple values in a single code snippet. 
For the final result, you should strictly make it the last SELECT operation you make.
Note: before you operate on any column, you have to transform the column into numeric values if possible.
SQLite uses double quotes for table names and column names: SELECT "column name" FROM "table name"; But we have processed table names and column names for you so that you can access them without quoting.
*** IMPORTANT ***: When using SELECT to view table contents, you HAVE TO add LIMIT 5 to prevent exceeding context limit.
"""

# Data-management tools only. TOOLS_SQL / TOOLS_PY (defined after the baselines) are
# baseline execute_code + these, so execute_code is identical in tool and no-tool runs.
_DATA_TOOLS_SQL = [
    {
        "type": "function",
        "function": {
            "name": "retrieve_relevant_tables",
            "description": (
                "*** IMPORTANT ***: There are so many input tables, most are NOT relevant to the query, making it hard "
                "to identify the necessary information to answer the query. This tool allows you to retrieve only "
                "tables actually relevant to the query."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "discover_join_relationships",
            "description": (
                "*** IMPORTANT ***: There are so many input tables, identifying what tables join with what tables can "
                "be hard. This tool allows you to get all joins between input tables (i.e., what tables can be joined, "
                "between what columns). This function also checks if there are missing intermediate tables that are "
                "implicitly required to join the selected tables and will output the final required table list."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table_list": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of tables to discover join relationships (ideally the tables selected that are "
                            "necessary to answer user query). If unknown, pass an empty list []."
                        ),
                    }
                },
                # strict mode: must include every key in properties
                "required": ["table_list"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transform_tables",
            "description": (
                "*** IMPORTANT ***: Some tables are not relational and processing them at scale can be hard. "
                "This tool allows you to transform all tables that are not relational using operations like transpose, "
                "pivot, and unpivot."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
]

_DATA_TOOLS_PY = [
    {
        "type": "function",
        "function": {
            "name": "retrieve_relevant_tables",
            "description": (
                "*** IMPORTANT ***: There are so many input tables, most are NOT relevant to the query, making it hard "
                "to identify the necessary information to answer the query. This tool allows you to retrieve only tables "
                "actually relevant to the query."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "discover_join_relationships",
            "description": (
                "*** IMPORTANT ***: There are so many input tables, identifying what tables join with what tables can be hard. "
                "This tool allows you to get all joins between input tables (i.e., what tables can be joined, between what columns). "
                "This function also checks if there are missing intermediate tables that are implicitly required to join the selected tables "
                "and will output the final required table list."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "table_list": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of tables to discover join relationships (ideally the tables selected that are necessary to answer user query). "
                            "**IMPORTANT:** The csv tables should be provided as the full table path. If unknown, pass []."
                        ),
                    }
                },
                "required": ["table_list"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transform_tables",
            "description": (
                "*** IMPORTANT ***: Some tables are not relational and processing them at scale can be hard. "
                "This tool allows you to transform all tables that are not relational using operations like transpose, pivot, and unpivot."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
]

FUNCTION_STOPPER = [
    {
        "type": "function",
        "function": {
            "name": "stopper",
            "description": "This function ends the tool calling sequence. You have to call this function when you think your result is finalized.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    }
]

TOOLS_SQL_BASELINE = [
    {
        "type": "function",
        "function": {
            "name": "execute_code", 
            "description": "Execute a SQL code string and return the output or error. You have to call this function when you output SQL code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The SQL code to execute"
                    }
                },
                "required": ["code"],
                "additionalProperties": False
            }
        }
    }
]

TOOLS_PY_BASELINE = [
    {
        "type": "function",
        "function": {
            "name": "execute_code", 
            "description": "Execute a Python code string and return the output or error. You have to call this function when you output Python code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code to execute"
                    }
                },
                "required": ["code"],
                "additionalProperties": False
            }
        }
    }
]

TOOLS_SQL = TOOLS_SQL_BASELINE + _DATA_TOOLS_SQL
TOOLS_PY = TOOLS_PY_BASELINE + _DATA_TOOLS_PY

DEFAULT_SYSTEM_PROMPT = (
    """You are a helpful AI assistant that answers user questions using data. You have access to functions. You MUST use the appropriate functions when needed — do not attempt to answer queries directly if functions can help provide a more accurate or complete response. Using functions correctly is essential to providing accurate answers. If you decide to invoke any of the function(s), you should only return the function calls in your response.

You MUST ASSUME USER INPUTS ARE SUFFICIENT and answer the query by calling functions.

If you decide to invoke any of the functions, you must return them using a JSON array of function calls:
```json
[
  {
    "function": "function_name1",
    "arguments": {
      "key1": "value1",
      "key2": "value2"
    }
  }
]
```
All strings must use double quotes ("), and any internal quotes or special characters must be properly escaped.

**IMPORTANT:** JSON does not support triple quotes or raw multi-line strings. If your function call includes multi-line code (e.g., in the code argument), it must be passed as a single string with escaped newlines. Do not use Python-style triple-quoted strings, as they will result in invalid JSON. ALSO, PLEASE LET YOUR brackets and curls match!!!!

**IMPORTANT:** DON'T write plain code - wrap them in the `execute_code` tool.
AGAIN, whenever you have code, CALL the `execute_code` function!!!!

**IMPORTANT:** You should keep calling tools when you don't have a valid results.

**IMPORTANT:** Once you have a reasonable result, you SHOULD STOP BY CALLING THE stopper function. Keep calling functions when no longer needed can hurt your performance.

It's to your best interest to only CALL ONE FUNCTION AT A TIME. Continue to output functions to call until you have fulfilled the user's request to the best of your ability. Once you have a valid result, it's very likely that there are no more functions to call, just dont output any function json and the system will consider the current turn complete and proceed to the next turn or task.

**Again, whenever you decide to call any functions, WRAP THEM INTO JSON FORMAT!! DON"T just say you would like to call any functions**

**Again, you MUST ASSUME USER INPUTS ARE SUFFICIENT and answer the query by calling functions. Start your response with FUNCTION CALLS rather than excuses like 'Your input is not sufficient.'**
"""
    + """
    Here is a list of functions in JSON format that you can invoke.\n
    """
    + """
    **IMPORTANT: All these provided functions are sufficient for you to answer user query, and you should keep calling them until you get a valid result.**
    **Again, whenever you decide to call any functions, WRAP THEM INTO JSON FORMAT!! DON"T just say you would like to call any functions**
    **Again, you MUST ASSUME USER INPUTS ARE SUFFICIENT and answer the query by calling functions. Start your response with FUNCTION CALLS rather than excuses like 'Your input is not sufficient.'**
    """
)