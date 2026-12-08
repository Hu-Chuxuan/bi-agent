import re
import json
import argparse
from pathlib import Path
from typing import Optional
from utils.prompt import (
    TOOLS_PY, TOOLS_SQL, TOOLS_PY_BASELINE, TOOLS_SQL_BASELINE,
    DEFAULT_SYSTEM_PROMPT, FUNCTION_STOPPER,
)

# Same per-mode tool spec as eval (tools/run_*.py) and RL (grpo_trainer.py).
_TOOLS_BY_MODE = {
    ("python", "tool"): TOOLS_PY,
    ("python", "no_tool"): TOOLS_PY_BASELINE,
    ("sql", "tool"): TOOLS_SQL,
    ("sql", "no_tool"): TOOLS_SQL_BASELINE,
}


def _json_dump(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def mode_from_path(path) -> tuple[str, str]:
    """Infer (language, tool_mode) from raw_traces/{model}_{python|sql}_{tool|no_tool}/... (see run.py)."""
    for part in reversed(Path(path).parts):
        m = re.search(r"_(python|sql)_(tool|no_tool)$", part)
        if m:
            return m.group(1), m.group(2)
    raise ValueError(f"Cannot infer language/tool mode from path: {path}; pass --language and --tool-mode.")


def transform_trace(path_or_file, language: Optional[str] = None, tool_mode: Optional[str] = None) -> list[dict]:
    """Convert a ChatGPT-style trace to the format required by the downstream tool."""
    if language is None or tool_mode is None:
        if not isinstance(path_or_file, (str, Path)):
            raise ValueError("language and tool_mode are required when passing a file object.")
        inferred_language, inferred_mode = mode_from_path(path_or_file)
        language = language or inferred_language
        tool_mode = tool_mode or inferred_mode

    if isinstance(path_or_file, (str, Path)):
        with open(path_or_file, "r", encoding="utf-8") as f:
            raw_traces = json.load(f)
    else:
        raw_traces = json.load(path_or_file)

    transformed: list[dict] = []
    system_prompt = DEFAULT_SYSTEM_PROMPT + str(_TOOLS_BY_MODE[(language, tool_mode)] + FUNCTION_STOPPER)
    transformed.append({"role": "system", "content": system_prompt})

    i = 0
    while i < len(raw_traces):
        msg = raw_traces[i]
        role = msg.get("role")

        if role == "user":
            transformed.append(msg)
            i += 1
            continue

        if role == "assistant":
            tool_calls = msg.get("tool_calls", [])
            if tool_calls:
                call_block = [
                    {
                        "function": call["function"]["name"],
                        "arguments": json.loads(call["function"]["arguments"] or "{}"),
                    }
                    for call in tool_calls
                ]
                formatted_calls = "```json\n" + _json_dump(call_block) + "\n```"
                transformed.append({"role": "assistant", "content": formatted_calls})

                responses = []
                j = i + 1
                while j < len(raw_traces) and raw_traces[j]["role"] == "tool":
                    responses.append(raw_traces[j]["content"])
                    j += 1

                transformed.append(
                    {
                        "role": "user",
                        "content": f"The responses of {formatted_calls} is {responses}",
                    }
                )
                i = j
                continue

            transformed.append(msg)
            i += 1
            continue

        i += 1

    return transformed


def transform_and_dump(
    path_to_trace: str,
    raw_dir: str = "raw_traces",
    output_dir: str = "transformed_traces",
    language: Optional[str] = None,
    tool_mode: Optional[str] = None,
) -> list[dict]:
    transformed = transform_trace(path_to_trace, language, tool_mode)
    src_path = Path(path_to_trace).resolve()

    try:
        raw_idx = src_path.parts.index(raw_dir)
    except ValueError:
        raise ValueError(f"'{raw_dir}' not found in path: {src_path}")

    relative_subpath = Path(*src_path.parts[raw_idx + 1:])
    new_root = Path(*src_path.parts[:raw_idx]) / output_dir
    out_path = new_root / relative_subpath
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(transformed, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(transformed)} messages to {out_path}")
    return transformed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", required=True, help="Path to raw trace JSON file")
    parser.add_argument("--raw-dir", default="raw_traces", help="Name of the raw traces root folder in the path")
    parser.add_argument("--output-dir", default="transformed_traces", help="Name of the output folder")
    parser.add_argument("--language", choices=["python", "sql"], default=None,
                        help="Override language (default: inferred from the trace path)")
    parser.add_argument("--tool-mode", choices=["tool", "no_tool"], default=None,
                        help="Override tool mode (default: inferred from the trace path)")
    args = parser.parse_args()

    transform_and_dump(args.filename, args.raw_dir, args.output_dir, args.language, args.tool_mode)
