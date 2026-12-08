import json
import io
import traceback
import contextlib
import ctypes
import threading

# Time limit (seconds) for one execution of model-generated code.
EXEC_TIMEOUT = 600


class ExecutionTimeout(Exception):
    pass


def _exec_with_timeout(code, env, timeout=EXEC_TIMEOUT):
    """exec(code, env), stopping it with ExecutionTimeout after `timeout` seconds."""
    errors = []

    def target():
        try:
            exec(code, env)
        except BaseException as e:
            errors.append(e)

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        # Raise ExecutionTimeout inside the worker. It takes effect at the next
        # Python bytecode, so a long call into C code finishes first.
        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(worker.ident), ctypes.py_object(ExecutionTimeout))
        worker.join(5)
        raise ExecutionTimeout(f"code execution exceeded {timeout} seconds and was terminated")
    if errors:
        raise errors[0]


def execute_tool(tool_call, queries, id, state, temp_folder, csv_list):
    tool_name = tool_call.function.name
    tool_args_json = tool_call.function.arguments
    tool_args = json.loads(tool_args_json)

    if tool_name != "execute_code":
        return {
            "tool_name": tool_name,
            "execution_results": {"outputs": f"[Error] Tool '{tool_name}' not found in function map."}
        }

    return {
        "tool_name": tool_name,
        "execution_results": execute_code(**tool_args, state=state)
    }


def execute_code(code: str, state: dict = None):
    buffer = io.StringIO()
    safe_globals = {} if state is None else dict(state)

    try:
        code = code.replace('; ', '\n')
        code = code.encode().decode('unicode_escape')
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
            _exec_with_timeout(code, safe_globals)
        result_value = safe_globals.get("result", None)
        return {
            "code": code,
            "result": result_value,
            "outputs": buffer.getvalue(),
            "state": safe_globals
        }
    except Exception:
        error_output = f"[ERROR] {traceback.format_exc()}"
        result_value = safe_globals.get("result", None)
        return {
            "code": code,
            "result": result_value,
            "outputs": error_output + "\n" + buffer.getvalue(),
            "state": safe_globals
        }
