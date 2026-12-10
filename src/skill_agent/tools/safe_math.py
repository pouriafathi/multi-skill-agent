"""A safe math evaluator, exposed to the agent as the `calculate` LangChain tool.

The calculator skill never lets the LLM produce the number: the model only turns the
user's words into an expression, and this module computes it. We parse the expression
with Python's `ast` module and walk the tree ourselves, allowing only numbers,
arithmetic operators and a whitelist of math functions. `eval` is never used, so code
execution is impossible, and size limits stop inputs such as 9**9**9 from hanging the
CLI.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable

from langchain_core.tools import tool

from skill_agent.text.persian import to_latin_digits

Number = int | float

MAX_EXPRESSION_LENGTH = 300
MAX_EXPONENT = 10_000
MAX_RESULT_DIGITS = 5_000
MAX_FACTORIAL = 1_000


class CalculationError(ValueError):
    """Raised for any expression we refuse or fail to evaluate. Messages are user-safe."""


# --- Normalization -------------------------------------------------------------------

# Symbols people (and models) use that Python does not understand.
_SYMBOL_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("×", "*"),
    ("·", "*"),
    ("÷", "/"),
    ("−", "-"),  # unicode minus
    ("–", "-"),  # en dash
    ("^", "**"),
    ("٫", "."),  # Persian decimal separator
    ("٬", ""),  # Persian thousands separator
)
_SQRT_NUMBER_RE = re.compile(r"√\s*(\d+(?:\.\d+)?)")
# "25%" means 25/100 only when it is not used as modulo ("10 % 3").
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[%٪](?!\s*[\d(])")


def normalize_expression(expression: str) -> str:
    """Rewrite Persian digits and common math symbols into Python syntax."""
    text = to_latin_digits(expression.strip())
    for old, new in _SYMBOL_REPLACEMENTS:
        text = text.replace(old, new)
    text = _SQRT_NUMBER_RE.sub(r"sqrt(\1)", text).replace("√", "sqrt")
    text = _PERCENT_RE.sub(r"(\1/100)", text)
    return text.replace("٪", "%")


# --- Allowed operations ----------------------------------------------------------------


def _safe_pow(base: Number, exponent: Number) -> Number:
    """Power with limits, so huge results fail fast instead of freezing the process."""
    if abs(exponent) > MAX_EXPONENT:
        raise CalculationError(f"the exponent is too large (limit is {MAX_EXPONENT})")
    exact_integer_power = (
        isinstance(base, int) and isinstance(exponent, int) and exponent > 0 and abs(base) > 1
    )
    # Estimate the digit count before computing, since the computation itself could hang.
    if exact_integer_power and exponent * math.log10(abs(base)) > MAX_RESULT_DIGITS:
        raise CalculationError("the result would be too large")
    result = base**exponent
    if isinstance(result, complex):
        raise CalculationError("the result is a complex number, which is not supported")
    return result


def _factorial(value: Number) -> int:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int) or value < 0:
        raise CalculationError("factorial needs a non-negative whole number")
    if value > MAX_FACTORIAL:
        raise CalculationError(f"factorial is limited to numbers up to {MAX_FACTORIAL}")
    return math.factorial(value)


def _log(value: Number, base: Number | None = None) -> float:
    return math.log(value) if base is None else math.log(value, base)


def _cbrt(value: Number) -> float:
    return math.copysign(abs(value) ** (1 / 3), value)


FUNCTIONS: dict[str, Callable[..., Number]] = {
    "sqrt": math.sqrt,
    "cbrt": _cbrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "exp": math.exp,
    "log": _log,
    "ln": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "radians": math.radians,
    "degrees": math.degrees,
    "factorial": _factorial,
    "pow": _safe_pow,
    "min": min,
    "max": max,
    "gcd": math.gcd,
    "lcm": math.lcm,
}
CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


# --- Evaluation ------------------------------------------------------------------------


def evaluate_expression(expression: str) -> Number:
    """Safely evaluate a math expression and return an int or float.

    Raises:
        CalculationError: for invalid syntax, disallowed elements, math errors
            (division by zero, domain errors) or results that are too large.
    """
    text = normalize_expression(expression)
    if not text:
        raise CalculationError("the expression is empty")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise CalculationError(f"the expression is longer than {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"invalid syntax in '{text}'") from exc
    return _tidy(_evaluate(tree.body))


def _evaluate(node: ast.AST) -> Number:
    """Recursively evaluate an AST node, allowing only whitelisted node types."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculationError(f"'{node.value!r}' is not a number")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        raise CalculationError(f"unknown name '{node.id}'")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        return _apply(_BINARY_OPERATORS[type(node.op)], left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Call):
        return _call(node)
    if isinstance(node, ast.Tuple):
        raise CalculationError(
            "commas are only allowed between function arguments; write 2400 instead of 2,400"
        )
    raise CalculationError(f"'{type(node).__name__}' is not allowed in a math expression")


def _call(node: ast.Call) -> Number:
    """Evaluate a call to a whitelisted function (positional arguments only)."""
    if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
        name = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
        raise CalculationError(f"function '{name}' is not allowed")
    if node.keywords:
        raise CalculationError("keyword arguments are not supported")
    args = [_evaluate(argument) for argument in node.args]
    return _apply(FUNCTIONS[node.func.id], *args)


def _apply(function: Callable[..., Number], *args: Number) -> Number:
    """Run an operation and translate Python math errors into CalculationError."""
    try:
        return function(*args)
    except CalculationError:
        raise
    except ZeroDivisionError as exc:
        raise CalculationError("division by zero") from exc
    except OverflowError as exc:
        raise CalculationError("the result is too large") from exc
    except (ValueError, TypeError) as exc:
        raise CalculationError(f"math error: {exc}") from exc


def _tidy(value: Number) -> Number:
    """Validate the final value and turn whole floats (e.g. 10.0) into ints."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalculationError("the expression did not produce a number")
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise CalculationError("the result is not a finite number")
        if value.is_integer() and abs(value) < 1e15:
            return int(value)
        return value
    if value.bit_length() > MAX_RESULT_DIGITS * 3.33:  # ~bits needed for that many digits
        raise CalculationError("the result is too large")
    return value


# --- Formatting ------------------------------------------------------------------------


def format_number(value: Number, *, grouping: bool = True) -> str:
    """Readable number: thousands separators and at most 10 significant digits for floats."""
    if isinstance(value, int):
        return f"{value:,}" if grouping else str(value)
    return f"{value:,.10g}" if grouping else f"{value:.10g}"


def parse_number(text: str) -> Number:
    """Inverse of format_number(grouping=False): read the tool's plain-text result."""
    cleaned = text.replace(",", "")
    try:
        return int(cleaned)
    except ValueError:
        return float(cleaned)


def pretty_expression(expression: str) -> str:
    """Display form of an expression: ^ for powers, × ÷ for multiply/divide, √ for sqrt."""
    text = normalize_expression(expression).replace("**", "^")
    text = text.replace("*", "×").replace("sqrt(", "√(")
    return re.sub(r"(?<!/)/(?!/)", "÷", text)


@tool("calculate")
def calculate(expression: str) -> str:
    """Evaluate one arithmetic expression and return the exact result.

    Use Python syntax: + - * / // % ** and parentheses. Available functions: sqrt,
    cbrt, log(x) or log(x, base), ln, log10, log2, exp, sin, cos, tan (radians), asin,
    acos, atan, radians, degrees, factorial, abs, round, floor, ceil, min, max, gcd,
    lcm. Constants: pi, e, tau. Write plain numbers without thousands separators.
    """
    return format_number(evaluate_expression(expression), grouping=False)
