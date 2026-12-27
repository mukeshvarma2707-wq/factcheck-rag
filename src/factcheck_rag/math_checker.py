import ast
import operator
import re
from decimal import Decimal, InvalidOperation

from factcheck_rag.normalizer import format_decimal

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_ISO_CURRENCY_RE = re.compile(
    r"(?:\b(?:INR|USD|EUR|GBP|ZAR|NAD|Rs\.?)\s*|[₹$€£])",
    re.IGNORECASE,
)

_EQUATION_RE = re.compile(
    r"(?P<lhs>(?:(?:\b(?:INR|USD|EUR|GBP|ZAR|NAD|Rs\.?)\s*)|[$₹€£\d,.\s+\-*/()%])+?)"
    r"\s*=\s*"
    r"(?:(?:\b(?:INR|USD|EUR|GBP|ZAR|NAD|Rs\.?)\s*)|[$₹€£]\s*)?"
    r"(?P<rhs>-?[\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)

_PCT_ADJUST_RE = re.compile(
    r"(?P<base>\d+(?:\.\d+)?)\s*(?P<op>[+-])\s*(?P<pct>\d+(?:\.\d+)?)\s*%"
)


def _normalize_lhs(lhs: str) -> str:
    cleaned = _ISO_CURRENCY_RE.sub("", lhs)
    cleaned = cleaned.replace(",", "").strip()
    # Rewrite "10000 + 18%" -> "(10000 * (1 + 18 / 100))"
    cleaned = _PCT_ADJUST_RE.sub(
        lambda m: f"({m.group('base')} * (1 {m.group('op')} {m.group('pct')} / 100))",
        cleaned,
    )
    # Rewrite any standalone "18%" -> "(18 / 100)"
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1 / 100)", cleaned)
    return cleaned


def _eval_ast(node: ast.AST) -> Decimal:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Decimal(str(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_ast(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ValueError("Division by zero")
        result = _ALLOWED_OPS[type(node.op)](left, right)
        if not isinstance(result, Decimal):
            raise ValueError(f"Expected Decimal, got {type(result).__name__}")
        return result
    raise ValueError("Unsupported AST expression")


def check_inline_equations(
    text: str,
    rel_tol: Decimal = Decimal("0.001"),
) -> tuple[list[tuple[str, str, str]], list[str]]:
    """
    Evaluates inline 'LHS = RHS' equations safely via AST.
    Returns (mismatches, verified_spans) where:
      - mismatches: list of (raw_span, expected_str, stated_str)
      - verified_spans: list of raw_span strings that evaluated correctly
    """
    mismatches: list[tuple[str, str, str]] = []
    verified_spans: list[str] = []

    for match in _EQUATION_RE.finditer(text):
        raw_span = match.group(0).strip()
        lhs_expr = _normalize_lhs(match.group("lhs"))
        rhs_raw = match.group("rhs").replace(",", "")

        if not any(ch in lhs_expr for ch in "+-*/"):
            continue

        try:
            tree = ast.parse(lhs_expr, mode="eval")
            expected = _eval_ast(tree.body)
            actual = Decimal(rhs_raw)
        except (SyntaxError, ValueError, InvalidOperation):
            continue

        if expected == 0:
            is_match = abs(actual) <= rel_tol
        else:
            is_match = abs(expected - actual) / abs(expected) <= rel_tol

        if is_match:
            verified_spans.append(raw_span)
        else:
            mismatches.append((raw_span, format_decimal(expected), format_decimal(actual)))

    return mismatches, verified_spans