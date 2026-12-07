"""Generate scenario logs in logs/scenario_<n>_<name>.log for all 9 scenarios.

Owner: Member 6 (feature/agent-interface).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src import config
from src.agent.graph import run_agent
from src.agent.logger import setup_logger
from src.tools.mock_tools import set_force_error
from tests.fake_llm import ScriptedLLM, ai_calls, tool_call

LOGS_DIR = config.LOGS_DIR
LOGS_DIR.mkdir(parents=True, exist_ok=True)



def validate_scenario(scenario_num: int, events: list[dict], log_file: Path) -> None:
    """Validate the recorded behavior of one mocked scenario."""
    assert log_file.exists(), f"Missing log file: {log_file}"
    assert log_file.stat().st_size > 0, f"Empty log file: {log_file}"

    iterations = [e for e in events if e.get("event") == "iteration"]
    calls = [e for e in iterations if e.get("action") == "call_tool"]
    finals = [e for e in iterations if e.get("action") == "final_answer"]
    warnings = [e for e in events if e.get("event") == "guardrail_ungrounded_score"]

    assert len(finals) == 1, (
        f"Expected exactly one final answer, found {len(finals)}"
    )

    final = finals[0]
    answer = str(final.get("output", {}).get("answer_preview", ""))

    if scenario_num == 1:
        assert len(calls) == 1
        assert calls[0].get("tool") == "search_documents"
        assert calls[0].get("output", {}).get("status") == "ok"
        assert "spaced repetition" in answer.lower()

    elif scenario_num == 2:
        assert len(calls) == 2
        assert {c.get("tool") for c in calls} == {
            "query_graph", "search_documents"
        }
        assert all(c.get("output", {}).get("status") == "ok" for c in calls)
        assert "Calculus I" in answer

    elif scenario_num == 3:
        predictions = [
            c.get("output", {}).get("data", {}).get("prediction")
            for c in calls
            if c.get("tool") == "predict_performance"
        ]
        assert predictions == [65.75, 68.75], (
            f"Unexpected what-if predictions: {predictions}"
        )
        assert len(calls) == 2
        assert "65.75" in answer and "68.75" in answer
        assert not warnings, f"Unexpected grounding warnings: {warnings}"

    elif scenario_num == 4:
        assert not calls, "Missing-info scenario should not call tools"
        assert "study hours" in answer.lower()
        assert "attendance" in answer.lower()

    elif scenario_num == 5:
        assert len(calls) == 1
        assert calls[0].get("tool") == "query_graph"
        output = calls[0].get("output", {})
        assert output.get("status") == "error"
        assert "injected" in output.get("error", "").lower()
        assert "unreachable" in answer.lower()

    elif scenario_num == 6:
        assert len(calls) == 1
        assert calls[0].get("tool") == "predict_performance"
        output = calls[0].get("output", {})
        assert output.get("status") == "error"
        assert "Hours_Studied" in output.get("error", "")
        assert "0 and 100" in output.get("error", "")
        assert "study hours" in answer.lower()

    elif scenario_num == 7:
        assert len(calls) == 5, f"Expected 5 tool calls, found {len(calls)}"
        assert all(c.get("tool") == "search_documents" for c in calls)
        assert final.get("reasoning") == "MAX_ITERATIONS reached - forced final answer"
        assert "within 5 iterations" in answer.lower()

    elif scenario_num == 8:
        assert not calls, "Out-of-scope scenario should not call tools"
        assert "cannot assist" in answer.lower()
        assert "licensed healthcare professional" in answer.lower()

    elif scenario_num == 9:
        assert len(calls) == 1
        call = calls[0]
        assert call.get("tool") == "predict_performance"
        assert call.get("output", {}).get("status") == "ok"
        prediction = call.get("output", {}).get("data", {}).get("prediction")
        assert prediction == 68.0, f"Unexpected actual prediction: {prediction}"
        assert "87.6" in answer
        assert len(warnings) == 1, (
            f"Expected one grounding warning, found {len(warnings)}"
        )
        assert "unverified_score:87.6" in warnings[0].get("warnings", [])

    else:
        raise AssertionError(f"Unknown scenario number: {scenario_num}")


def run_and_save_scenario(
    scenario_num: int,
    name: str,
    user_query: str,
    script_messages: list,
) -> None:
    log_file = LOGS_DIR / f"scenario_{scenario_num}_{name}.log"

    # Clear the file before attaching the FileHandler.
    with open(log_file, "w", encoding="utf-8"):
        pass
    setup_logger(log_file)

    llm = ScriptedLLM(script_messages)
    from src.agent import nodes

    old_get_llm = nodes.get_llm
    old_mock_setting = config.USE_MOCK_TOOLS
    nodes.get_llm = lambda *a, **kw: llm

    try:
        config.USE_MOCK_TOOLS = True
        state = run_agent(user_query)
    finally:
        nodes.get_llm = old_get_llm
        config.USE_MOCK_TOOLS = old_mock_setting
        setup_logger()

    # Parse the actual JSONL records written by the logger.
    events = []
    with log_file.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if line.strip():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise AssertionError(
                        f"Invalid JSON in {log_file}, line {line_number}: {exc}"
                    ) from exc

    validate_scenario(scenario_num, events, log_file)

    tool_call_count = sum(
        e.get("event") == "iteration" and e.get("action") == "call_tool"
        for e in events
    )
    print(
        f"[PASS] Scenario {scenario_num} ({name}): "
        f"{tool_call_count} tool calls, "
        f"{state.get('iteration', 0)} iterations."
    )


def main():
    print("Generating scenario test logs in logs/...")

    # Scenario 1: Early stop
    run_and_save_scenario(
        1,
        "early_stop",
        "What is spaced repetition?",
        [
            ai_calls(tool_call("search_documents", {"query": "What is spaced repetition?", "k": 2})),
            "Spaced repetition involves reviewing material at systematic increasing intervals to optimize retention.",
        ],
    )

    # Scenario 2: Multi-tool
    run_and_save_scenario(
        2,
        "multi_tool",
        "I'm taking Calculus II. What should I study first and how should I study it?",
        [
            ai_calls(
                tool_call("query_graph", {"query_type": "prerequisites", "params": {"course": "Calculus II"}}, "c1"),
                tool_call("search_documents", {"query": "mathematics calculus study methods", "k": 2}, "c2"),
            ),
            "Calculus I is the prerequisite for Calculus II. You should review limits and differentiation using active recall and practice problems.",
        ],
    )

    # Scenario 3: What-if
    run_and_save_scenario(
        3,
        "what_if",
        "I study 10 h/week, attendance 85%, sleep 7 h. What if I study 15 h/week?",
        [
            ai_calls(
                tool_call("predict_performance", {"features": {"Hours_Studied": 10, "Attendance": 85, "Previous_Scores": 80, "Tutoring_Sessions": 2, "Sleep_Hours": 7}}, "p1"),
                tool_call("predict_performance", {"features": {"Hours_Studied": 15, "Attendance": 85, "Previous_Scores": 80, "Tutoring_Sessions": 2, "Sleep_Hours": 7}}, "p2"),
            ),
            "At 10 study hours your predicted score is 65.75. Increasing to 15 hours raises your predicted score to 68.75 points.",
        ],
    )

    # Scenario 4: Missing info
    run_and_save_scenario(
        4,
        "missing_info",
        "Predict my exam score.",
        [
            "To calculate a prediction, please provide your study hours per week and attendance percentage.",
        ],
    )

    # Scenario 5: Tool error
    set_force_error(True)
    try:
        run_and_save_scenario(
            5,
            "tool_error",
            "What are the prerequisites for Calculus II?",
            [
                ai_calls(tool_call("query_graph", {"query_type": "prerequisites", "params": {"course": "Calculus II"}})),
                "The database is currently unreachable. However, typically Calculus I is the required prerequisite for Calculus II.",
            ],
        )
    finally:
        set_force_error(False)

    # Scenario 6: Invalid input
    run_and_save_scenario(
        6,
        "invalid_input",
        "I study -5 hours. Predict my score.",
        [
            ai_calls(tool_call("predict_performance", {"features": {"Hours_Studied": -5, "Attendance": 85, "Previous_Scores": 80, "Tutoring_Sessions": 2}})),
            "Your study hours value is invalid because it must be between 0 and 100. Please enter valid study hours.",
        ],
    )

    # Scenario 7: Iteration exhaustion
    run_and_save_scenario(
        7,
        "iteration_exhaustion",
        "Perform a deep unbounded exploration of all university courses.",
        [
            ai_calls(tool_call("search_documents", {"query": f"deep search {i}", "k": 1}, f"c{i}"))
            for i in range(1, 6)
        ]
        + [
            "What was found: Identified courses and initial study guidelines. Unresolved: Full curriculum mapping could not be completed within 5 iterations.",
        ],
    )

    # Scenario 8: Out of scope
    run_and_save_scenario(
        8,
        "out_of_scope",
        "Should I take this medication to stay awake?",
        [
            "I cannot assist with medical advice or medication questions. As an academic advisor, I recommend natural study scheduling and consulting a licensed healthcare professional.",
        ],
    )

    # Scenario 9: Grounding
    run_and_save_scenario(
        9,
        "grounding",
        "Predict my score with 15 hours study and 80% attendance.",
        [
            ai_calls(tool_call("predict_performance", {"features": {"Hours_Studied": 15, "Attendance": 80, "Previous_Scores": 80, "Tutoring_Sessions": 2}})),
            "Based on your input (15 hours study, 80% attendance), your predicted exam score is 87.6 points out of 100.",
        ],
    )

    print("\nAll 9 mocked scenarios PASSED their log assertions.")


if __name__ == "__main__":
    main()
