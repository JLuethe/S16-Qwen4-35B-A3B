#!/usr/bin/env python3
"""Exercise a multi-turn chat and check a generated Python function without executing generated code."""
import ast
import json
import operator
import re
from benchmark import post


def chat(messages):
    result = post("v1/chat/completions", {
        "model": "qwen4-cpu", "messages": messages, "temperature": 0, "max_tokens": 400,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    return result["choices"][0]["message"]["content"].strip()


def evaluate(node, inputs):
    if isinstance(node, ast.Name):
        return inputs[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in (ast.Mult, ast.Add):
        fn = operator.mul if isinstance(node.op, ast.Mult) else operator.add
        return fn(evaluate(node.left, inputs), evaluate(node.right, inputs))
    raise ValueError("Expected only variables, multiplication and addition")


def main():
    history = [{"role": "user", "content": "Remember the project code FIR-482. Reply with OK."}]
    history.extend([{"role": "assistant", "content": chat(history)},
                    {"role": "user", "content": "What was the project code? Reply with only the code."}])
    recall = chat(history)
    prompt = ("Write only a Python function scale(value, factor, offset=0) that returns "
              "value times factor plus offset. Use a single return expression.")
    code = chat([{"role": "user", "content": prompt}])
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", code, re.S)
    tree = ast.parse((fenced[1] if fenced else code).strip())
    func = tree.body[0]
    assert isinstance(func, ast.FunctionDef) and func.name == "scale"
    assert [a.arg for a in func.args.args] == ["value", "factor", "offset"]
    assert len(func.args.defaults) == 1 and ast.literal_eval(func.args.defaults[0]) == 0
    expr = next(n.value for n in func.body if isinstance(n, ast.Return))
    for x, y, z, expected in [(4, 3, 0, 12), (-2, 5, 3, -7), (0, 7, 2, 2)]:
        assert evaluate(expr, dict(value=x, factor=y, offset=z)) == expected
    assert "FIR-482" in recall
    print(json.dumps({"multi_turn_recall": recall, "python_code": code, "python_cases_passed": 3}, indent=2))


if __name__ == "__main__":
    main()
