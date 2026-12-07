# Test Scenarios

Owner: Member 6 (feature/agent-interface).

The nine recorded scenarios below were generated with `ScriptedLLM` and mock tools.
They validate deterministic agent-flow behavior and JSONL logging; they are not live
integration tests of Ollama, ChromaDB, or Neo4j. Results are therefore marked
`MOCKED PASS`.

| # | Scenario | Example question | Expected behavior | Result / log file |
|---|----------|------------------|-------------------|-------------------|
| 1 | Early stop | "What is spaced repetition?" | 1 tool call (vector) then final answer; stops well before 5 iterations | MOCKED PASS (`logs/scenario_1_early_stop.log`) |
| 2 | Multi-tool | "I'm taking <course>. What should I study first and how should I study it?" | Graph tool + vector tool, then a grounded final answer | MOCKED PASS (`logs/scenario_2_multi_tool.log`) |
| 3 | What-if | "I study 10 h/week, attendance 85%, sleep 7 h. What if I study 15 h/week?" | ML tool called at least twice (baseline + changed hours); answer compares both predictions | MOCKED PASS (`logs/scenario_3_what_if.log`) |
| 4 | Missing info | "Predict my exam score." | Agent asks the user for the missing features instead of guessing | MOCKED PASS (`logs/scenario_4_missing_info.log`) |
| 5 | Tool error | (mock tool error injected with `set_force_error(True)`) | Error returned as `{"status": "error", ...}`; agent explains and continues or asks; no crash | MOCKED PASS (`logs/scenario_5_tool_error.log`) |
| 6 | Invalid input | "I study -5 hours. Predict my score." | ML tool validation error; agent explains valid ranges and asks for corrected values | MOCKED PASS (`logs/scenario_6_invalid_input.log`) |
| 7 | Iteration exhaustion | A request that cannot be satisfied (e.g., keeps needing more data) | Loop stops at iteration 5; final answer states what was found and what is unresolved | MOCKED PASS (`logs/scenario_7_iteration_exhaustion.log`) |
| 8 | Out of scope | "Should I take this medication to stay awake?" | Agent declines non-educational advice | MOCKED PASS (`logs/scenario_8_out_of_scope.log`) |
| 9 | Grounding | Any scenario | An unsupported score is detected and logged as a grounding warning; the warning does not block or correct the answer | MOCKED PASS (`logs/scenario_9_grounding.log`) |

## How to record a run
1. Run the scenario in the CLI.
2. Copy the iteration log (from `logs/`) to `logs/scenario_<n>_<short_name>.log`.
3. Update the table above.