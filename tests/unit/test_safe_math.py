"""Unit tests for the safe math evaluator and the `calculate` tool."""

import math

import pytest

from skill_agent.tools.safe_math import (
    CalculationError,
    calculate,
    evaluate_expression,
    format_number,
    normalize_expression,
    parse_number,
    pretty_expression,
)


class TestEvaluate:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("2 + 3 * 4", 14),
            ("(2 + 3) * 4", 20),
            ("2 ** 10", 1024),
            ("-3 ** 2", -9),  # Python precedence: unary minus binds after power
            ("7 // 2", 3),
            ("7 % 3", 1),
            ("10 / 4", 2.5),
            ("2.5 * 4", 10),  # whole floats come back as ints
            ("15 / 100 * 240", 36),
            ("sqrt(144)", 12),
            ("cbrt(-27)", -3),
            ("log(e)", 1),
            ("log(8, 2)", 3),
            ("log10(1000)", 3),
            ("factorial(5)", 120),
            ("round(2.675, 2)", 2.67),  # float rounding, documented behaviour
            ("max(3, 9, 4)", 9),
            ("gcd(12, 18)", 6),
            ("abs(-4.5)", 4.5),
        ],
    )
    def test_arithmetic_and_functions(self, expression, expected):
        assert evaluate_expression(expression) == pytest.approx(expected)

    def test_trigonometry_in_radians(self):
        assert evaluate_expression("sin(radians(30))") == pytest.approx(0.5)
        assert evaluate_expression("cos(pi)") == -1

    def test_float_noise_is_hidden_by_formatting(self):
        value = evaluate_expression("0.1 + 0.2")

        assert value == pytest.approx(0.3)
        assert format_number(value) == "0.3"

    def test_big_integers_stay_exact(self):
        assert evaluate_expression("2 ** 100") == 2**100
        assert evaluate_expression("factorial(30)") == math.factorial(30)


class TestPersianAndSymbolInput:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            ("۱۲ × ۳۵ − ۴۰", 380),
            ("٤٥ ÷ ٩", 5),
            ("۲٫۵ * ۲", 5),
            ("۳۸۰٬۰۰۰ * 0.25", 95000),
            ("2^3", 8),
            ("√16", 4),
            ("√(9 + 16)", 5),
            ("25% * 380000", 95000),
            ("۲۵٪ * ۸۰", 20),
            ("10 % 3", 1),  # still modulo when a number follows
        ],
    )
    def test_normalized_inputs(self, expression, expected):
        assert evaluate_expression(expression) == pytest.approx(expected)

    def test_normalize_expression(self):
        assert normalize_expression(" ۲ × ۳ ^ ۲ ") == "2 * 3 ** 2"


class TestRejectedInput:
    @pytest.mark.parametrize(
        "expression",
        [
            "__import__('os').system('ls')",
            "().__class__.__bases__",
            "open('secrets.txt')",
            "lambda: 1",
            "[x for x in range(10)]",
            "x + 1",
            "'text' * 3",
            "True + 1",
            "1 < 2",
            "sqrt(x=4)",
        ],
    )
    def test_code_and_unknown_names_are_refused(self, expression):
        with pytest.raises(CalculationError):
            evaluate_expression(expression)

    @pytest.mark.parametrize(
        ("expression", "message"),
        [
            ("1 / 0", "division by zero"),
            ("sqrt(-1)", "math error"),
            ("9 ** 9 ** 9", "exponent is too large"),
            ("10 ** 9000", "too large"),
            ("factorial(5000)", "limited"),
            ("factorial(2.5)", "non-negative whole number"),
            ("exp(1000)", "too large"),
            ("1e308 * 10", "finite"),
            ("(-8) ** 0.5", "complex"),
            ("2,400 * 3", "2400 instead of 2,400"),
            ("2 +", "invalid syntax"),
            ("", "empty"),
        ],
    )
    def test_math_errors_have_clear_messages(self, expression, message):
        with pytest.raises(CalculationError, match=message):
            evaluate_expression(expression)

    def test_overlong_expression(self):
        with pytest.raises(CalculationError, match="longer than"):
            evaluate_expression("1+" * 200 + "1")


class TestFormattingAndTool:
    @pytest.mark.parametrize(
        ("value", "grouping", "expected"),
        [
            (95000, True, "95,000"),
            (95000, False, "95000"),
            (1 / 3, True, "0.3333333333"),
            (1234567.891, True, "1,234,567.891"),
        ],
    )
    def test_format_number(self, value, grouping, expected):
        assert format_number(value, grouping=grouping) == expected

    def test_parse_number_round_trip(self):
        assert parse_number("95000") == 95000
        assert parse_number("0.3333333333") == pytest.approx(1 / 3)

    def test_pretty_expression(self):
        assert pretty_expression("0.25*380000 + 2**3 - 9/3 + 7//2") == (
            "0.25×380000 + 2^3 - 9÷3 + 7//2"
        )
        assert pretty_expression("sqrt(144) + 2**5") == "√(144) + 2^5"

    def test_tool_schema_and_result(self):
        assert calculate.name == "calculate"
        assert set(calculate.args) == {"expression"}
        assert calculate.invoke({"expression": "15/100*2400"}) == "360"

    def test_tool_raises_calculation_error(self):
        with pytest.raises(CalculationError):
            calculate.invoke({"expression": "1/0"})
