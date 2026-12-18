"""HYBRID (neuro-symbolic) pipeline:

    problem text --(LLM formalizer)--> IR --(validation)--> Z3 solver --(presentation)--> answer

This is the main thing your team builds. The plumbing is here; the parts marked TODO(team) are yours.
Suggested order of work:
1. write FORMALIZER_PROMPT and get formalize() returning sensible IR for one simple problem;
2. implement validate_ir();
3. add ONE retry with feedback in solve();
4. fix run_solver() so that "unique" and "multiple" can be told apart;
5. (extension) replace the LLM-based present() with deterministic code for some problem types.

See docs/ir.md for the IR format.
"""
import json
from typing import Any, Optional

from pydantic import BaseModel, Field

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    """The hybrid pipeline could not produce an answer (recorded by run.py as an error, not as status "none")."""


class IRModel(BaseModel):
    """JSON schema the formalizer must follow. Keep it in sync with docs/ir.md."""
    variables: dict[str, Any]
    all_different: list[list[str]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    objective: Optional[dict[str, str]] = None


# Compact IR description for the model. You may edit it, but keep it consistent with ir_solver.py.
IR_SPEC = """IR format (JSON):
{
  "variables": {"<name>": [lo, hi]  or  {"values": [v1, v2, ...]}},     integer variables and their domains
  "all_different": [["<name>", ...], ...],                                 groups whose values must all differ
  "constraints": ["<expression>", ...],                                    every expression must be true
  "objective": {"maximize": "<expression>"}  or  {"minimize": "<expression>"}   ONLY for optimisation problems
}
Expressions may use: integer numbers, variable names, + - * // %, == != < <= > >=, and, or, not, abs(), parentheses.
Inside arithmetic a comparison counts as 1 (true) or 0 (false), e.g. "(A == 1) + (B == 1) == 1".
Variable names must be identifiers: letters, digits and underscores only, no spaces."""

SYSTEM = "You translate logic puzzles into a formal constraint representation. You answer only with JSON."

FORMALIZER_PROMPT = """Translate the puzzle below into the IR format. Do not solve the puzzle.

Rules:
- Use clear identifier names (letters, digits, underscores; no spaces).
- Prefer one integer variable per entity or slot; keep domains as small as possible.
- For boolean conditions inside arithmetic, use comparisons like "(A == 1) + (B == 1) == 1".
- For knights-and-knaves statements, encode truth-teller as 1 and liar as 0, and model "X says S" as "X == (<S>)".
- Include implicit real-world facts only when needed by the puzzle (e.g. calendar days, weekdays, ordering).
- Do not add commentary outside JSON.

Example (demo puzzle, NOT from any team set):
Puzzle: Regional, Intercity, and Express depart at distinct hours from 1 to 3. Express is not 1. Regional leaves earlier than Intercity. Intercity is not 3.
IR:
{{
  "variables": {{"Regional": [1, 3], "Intercity": [1, 3], "Express": [1, 3]}},
  "all_different": [["Regional", "Intercity", "Express"]],
  "constraints": ["Express != 1", "Regional < Intercity", "Intercity != 3"]
}}

{ir_spec}

Puzzle:
{text}
{feedback}"""


def formalize(problem: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt."""
    fb = f"\nYour previous encoding was rejected:\n{feedback}\nFix these problems.\n" if feedback else ""
    prompt = FORMALIZER_PROMPT.format(ir_spec=IR_SPEC, text=problem["text"], feedback=fb)
    parsed, raw = llm.ask_json(prompt, IRModel, system=SYSTEM)
    return parsed.model_dump(exclude_none=True)


def validate_ir(ir: dict) -> list:
    """Return a list of human-readable error messages; an empty list means the IR is valid."""
    errors: list[str] = []
    if not isinstance(ir, dict):
        return ["IR must be a JSON object."]

    variables = ir.get("variables")
    if not isinstance(variables, dict) or not variables:
        errors.append("variables must be a non-empty object.")
        return errors

    for name, domain in variables.items():
        if not isinstance(name, str) or not name.isidentifier():
            errors.append(f"invalid variable name: {name!r}")
            continue
        if isinstance(domain, list):
            if len(domain) != 2 or not all(type(x) is int for x in domain):
                errors.append(f"domain for {name} must be [lo, hi] of integers.")
            elif domain[0] > domain[1]:
                errors.append(f"domain for {name} has lo > hi: {domain}.")
        elif isinstance(domain, dict) and set(domain.keys()) == {"values"}:
            vals = domain["values"]
            if not isinstance(vals, list) or not vals or not all(type(x) is int for x in vals):
                errors.append(f"domain values for {name} must be a non-empty list of integers.")
        else:
            errors.append(f"unsupported domain for {name}: {domain!r}")

    all_diff = ir.get("all_different", [])
    if not isinstance(all_diff, list):
        errors.append("all_different must be a list of variable-name lists.")
    else:
        for group in all_diff:
            if not isinstance(group, list) or not all(isinstance(v, str) for v in group):
                errors.append(f"invalid all_different group: {group!r}")
                continue
            for v in group:
                if v not in variables:
                    errors.append(f"unknown variable in all_different: {v}")

    constraints = ir.get("constraints", [])
    if not isinstance(constraints, list) or not all(isinstance(c, str) for c in constraints):
        errors.append("constraints must be a list of strings.")

    objective = ir.get("objective")
    if objective is not None:
        if not isinstance(objective, dict) or len(objective) != 1:
            errors.append("objective must have a single 'maximize' or 'minimize' key.")
        else:
            key, expr = next(iter(objective.items()))
            if key not in ("maximize", "minimize") or not isinstance(expr, str):
                errors.append(f"invalid objective spec: {objective!r}")

    if not errors:
        try:
            ir_solver.build(ir)
        except (ValueError, KeyError) as e:
            errors.append(f"IR build/syntax error: {e}")

    return errors


def run_solver(ir: dict) -> dict:
    """Run Z3 on the IR. limit=2 distinguishes 'unique' (1) from 'multiple' (>=2)."""
    return ir_solver.solve(ir, limit=2)


PRESENT_PROMPT = """A puzzle has been solved by a constraint solver. Rewrite the solver's result in the required
answer format. Do NOT solve the puzzle again - only translate the solver's assignment.

Puzzle:
{text}

Encoding used by the solver:
{ir}

Solver assignment (variable -> value):
{assignment}

{answer_format}"""


def present(problem: dict, ir: dict, result: dict) -> dict:
    """Turn the solver result into the required answer format.

    Provided baseline: the model translates the assignment. This is a weak point - the model can
    introduce errors AFTER the solver. Status and objective are always taken from the solver, never
    from the model. Extension: write deterministic code for problem types where the mapping is obvious.
    """
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump()
    prompt = PRESENT_PROMPT.format(text=problem["text"], ir=json.dumps(ir, ensure_ascii=False),
                                   assignment=json.dumps(result["solutions"][0], ensure_ascii=False),
                                   answer_format=problem["answer_format"])
    parsed, raw = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump()


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced."""
    trace = {"attempts": []}

    ir = formalize(problem)
    errors = validate_ir(ir)
    trace["attempts"].append({"ir": ir, "errors": errors})

    if errors:
        feedback = "\n".join(errors)
        ir = formalize(problem, feedback=feedback)
        errors = validate_ir(ir)
        trace["attempts"].append({"ir": ir, "errors": errors})
        if errors:
            raise HybridError("invalid IR after retry: " + "; ".join(errors))

    try:
        result = run_solver(ir)
    except ValueError as e:                      # the solver rejected the IR
        raise HybridError(f"solver rejected the IR: {e}") from e
    trace["solver"] = {"status": result["status"], "n_solutions": len(result["solutions"]),
                       "objective": result.get("objective"),
                       "first_solution": result["solutions"][0] if result["solutions"] else None}

    answer = present(problem, ir, result)
    return {"answer": answer, "trace": trace}