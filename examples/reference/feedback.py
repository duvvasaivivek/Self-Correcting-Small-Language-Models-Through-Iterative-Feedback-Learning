"""Arithmetic feedback uses only the draft. Numeric scoring is separate."""

import ast
import re
from decimal import Decimal
from fractions import Fraction
from operator import add, mul, sub, truediv

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
OPERATORS = {ast.Add: add, ast.Sub: sub, ast.Mult: mul, ast.Div: truediv}


def numeric_value(text):
    text = text.strip()
    if len(text) <= 64 and re.fullmatch(NUMBER, text, re.ASCII):
        return Fraction(Decimal(text.replace(",", "")))
    return None


def extract_answer(text):
    lines = text.strip().splitlines()
    if lines and lines[-1].startswith("Final answer:"):
        return numeric_value(lines[-1].partition(":")[2])
    return None


def arithmetic(expression):
    expression = expression.strip()
    if len(expression) > 128 or not re.fullmatch(r"[0-9. \t()+*/-]+", expression):
        raise ValueError("Unsupported expression")

    def visit(node):
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Constant):
            value = numeric_value(ast.get_source_segment(expression, node) or "")
            if value is not None:
                return value
        raise ValueError("Unsupported calculation")

    return visit(ast.parse(expression, mode="eval").body)


def check_draft(draft):
    notes = []
    calculations = [line.strip()[5:].strip() for line in draft.splitlines()
                    if line.strip().startswith("Calc:")]
    if not calculations:
        notes.append("Include explicit Calc: lines for the arithmetic.")
    for equation in calculations:
        lhs, delimiter, rhs = equation.partition("=")
        label = equation[:128]
        try:
            claimed = numeric_value(rhs)
            if not delimiter or claimed is None:
                raise ValueError("Malformed equation")
            if arithmetic(lhs) != claimed:
                notes.append(f"Recheck `{label}`.")
        except (ValueError, SyntaxError, ZeroDivisionError):
            notes.append(f"Rewrite `{label}` as a valid arithmetic equation.")
        if len(notes) >= 2:
            break
    if extract_answer(draft) is None:
        notes.append("End with Final answer: followed by a number.")
    return " ".join(notes) or "No arithmetic errors detected. Check the reasoning."


def reference_target(solution):
    reasoning, marker, answer = solution.rpartition("####")
    if not marker or numeric_value(answer) is None:
        raise ValueError("Invalid GSM8K reference")
    lines = []
    for line in reasoning.strip().splitlines():
        equations = re.findall(r"<<([^<>]+)>>", line)
        lines.append(re.sub(r"<<[^<>]+>>", "", line).strip())
        lines.extend(f"Calc: {equation}" for equation in equations)
    return "\n".join([*(line for line in lines if line), f"Final answer: {answer.strip()}"])
