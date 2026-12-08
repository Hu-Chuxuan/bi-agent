import json
import re
import os
import uuid
import shutil

from typing import List

# RL reward uses the same scoring as evaluation (copy of tools/utils/evaluate.py).
from .evaluate import compare_with_timeout  # noqa: F401  (imported by grpo_trainer)


class ToolFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class ToolCall:
    def __init__(self, function: ToolFunction):
        self.function = function


def extract_first_json(text):
    start = re.search(r"[\[{]", text)
    if not start:
        return None

    stack = []
    i = start.start()
    for j in range(i, len(text)):
        c = text[j]
        if c in "[{":
            stack.append(c)
        elif c in "]}":
            if not stack:
                return None
            opener = stack.pop()
            if (opener == "[" and c != "]") or (opener == "{" and c != "}"):
                return None
            if not stack:
                return text[i:j+1]
    return None


def parse_tool_call_string_sql(tool_call_string: str) -> List[ToolCall]:
    """Parse tool call from SQL model output; handles ```json, ```sql, bare SELECT, and plain JSON."""
    try:
        match = re.search(r"```json\s*(\[\s*{.*?}\s*]|\{.*?\})\s*```", tool_call_string, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            match = re.search(r"```sql\s+(.*?)```", tool_call_string, re.DOTALL)
            if match:
                code = match.group(1).strip()
                return [ToolCall(function=ToolFunction(name='execute_code', arguments={"code": code}))]
            if tool_call_string.strip().startswith("SELECT"):
                code = tool_call_string.strip()
                return [ToolCall(function=ToolFunction(name='execute_code', arguments={"code": code}))]
            json_str = extract_first_json(tool_call_string)
            if json_str is None:
                json_str = tool_call_string.strip()

        data = json.loads(json_str)

        if isinstance(data, list) and all(isinstance(s, str) for s in data):
            parsed = []
            for s in data:
                try:
                    parsed.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
            data = parsed

        if isinstance(data, dict):
            data = [data]
        elif not isinstance(data, list):
            return []

        tool_calls = []
        for item in data:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "function" and "name" in item and "parameters" in item:
                func_name = item["name"]
                arguments = item["parameters"]
            elif "function" in item and "arguments" in item:
                func_name = item["function"]
                arguments = item["arguments"]
            else:
                continue
            if isinstance(arguments, (dict, list)):
                args_json = json.dumps(arguments)
            else:
                continue
            tool_calls.append(ToolCall(function=ToolFunction(name=func_name, arguments=args_json)))

        return tool_calls

    except Exception as e:
        print(f"[parse_tool_call_string] Error: {e}")
        return []


def parse_tool_call_string_python(tool_call_string: str) -> List[ToolCall]:
    """Parse tool call from Python model output; handles ```json, ```python, bare import, and plain JSON."""
    try:
        match = re.search(r"```json\s*(\[\s*{.*?}\s*]|\{.*?\})\s*```", tool_call_string, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            match = re.search(r"```python\s+(.*?)```", tool_call_string, re.DOTALL)
            if match:
                code = match.group(1).strip()
                return [ToolCall(function=ToolFunction(name='execute_code', arguments={"code": code}))]
            if tool_call_string.strip().startswith("import"):
                code = tool_call_string.strip()
                return [ToolCall(function=ToolFunction(name='execute_code', arguments={"code": code}))]
            json_str = extract_first_json(tool_call_string)
            if json_str is None:
                json_str = tool_call_string.strip()

        data = json.loads(json_str)

        try:
            if isinstance(data, str) and re.match(r'^\s*[\[{]', data):
                data = json.loads(data)
        except Exception:
            pass

        if isinstance(data, list) and all(isinstance(s, str) for s in data):
            parsed = []
            for s in data:
                try:
                    parsed.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
            data = parsed

        if isinstance(data, dict):
            data = [data]
        elif not isinstance(data, list):
            return []

        tool_calls = []
        for item in data:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "function" and "name" in item and "parameters" in item:
                func_name = item["name"]
                arguments = item["parameters"]
            elif "function" in item and "arguments" in item:
                func_name = item["function"]
                arguments = item["arguments"]
            else:
                continue
            if isinstance(arguments, (dict, list)):
                args_json = json.dumps(arguments)
            else:
                continue
            tool_calls.append(ToolCall(function=ToolFunction(name=func_name, arguments=args_json)))

        return tool_calls

    except Exception as e:
        print(f"[parse_tool_call_string] Error: {e}")
        return []


def create_temp_folder(folder):
    unique_id = uuid.uuid4().hex
    folder_name = f"{folder}_{unique_id}"
    src_path = os.path.join(os.environ.get("RFT_DATA_DIR", "rft_data"), folder)
    dst_path = f"./temp/{folder_name}/"

    os.makedirs(dst_path, exist_ok=True)
    if os.path.exists(src_path):
        for root, dirs, files in os.walk(src_path):
            rel_path = os.path.relpath(root, src_path)
            target_dir = os.path.join(dst_path, rel_path)
            os.makedirs(target_dir, exist_ok=True)
            for file in files:
                shutil.copy2(os.path.join(root, file), os.path.join(target_dir, file))

    return dst_path


def clean_tool_call_str(s: str) -> str:
    if "\\n" in s or "\n" not in s:
        return s
    return s.replace("\n", "\\n").replace("\r", "\\r")


def sanitize_name(name: str) -> str:
    name = name.replace("'", "").replace('"', '')
    name = re.sub(r'[^A-Za-z0-9]', '_', name)
    if re.match(r'^\d', name):
        name = '_' + name
    return name
