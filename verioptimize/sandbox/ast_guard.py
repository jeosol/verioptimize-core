# Anti-Reward Hacking Gate
# Before executing any rollout, block trivial reward-hacking vectors (network calls, process spawning, reading test files, or mutating global state).

import ast

FORBIDDEN_MODULES = {
    "os", "sys", "subprocess", "shutil", "socket", "urllib",
    "requests", "ctypes", "multiprocessing", "threading", "builtins",
    "importlib", "pickle", "marshal", "inspect", "gc", "sqlite"
}

FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr"}

def validate_candidate_ast(code: str, expected_func_name: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

    has_target_func = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == expected_func_name:
            has_target_func = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    return False, f"Forbidden import-from: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden builtin call: {node.func.id}"

    if not has_target_func:
        return False, f"Missing target function: {expected_func_name}"
    return True, "OK"

