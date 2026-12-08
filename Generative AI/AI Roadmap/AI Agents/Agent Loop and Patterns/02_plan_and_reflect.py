"""Module 2 - Plan-first execution with reflection, revisions, and a step limit."""
import json

from common import ask, get_client, strip_fences

MAX_REVISIONS = 2


def chat(client, prompt: str) -> str:
    return ask(client, [{"role": "user", "content": prompt}]).choices[0].message.content


def make_plan(client, goal: str) -> list[str]:
    text = chat(
        client,
        "Break this goal into at most 4 short steps. Return ONLY a JSON list of strings.\n"
        f"Goal: {goal}",
    )
    return json.loads(strip_fences(text))


def run_step(client, goal: str, step: str, notes: str) -> str:
    return chat(
        client,
        f"Overall goal: {goal}\nNotes so far:\n{notes}\n\n"
        f"Do this step and reply in 2 sentences: {step}",
    )


def reflect(client, goal: str, result: str) -> str:
    return chat(
        client,
        f"Goal: {goal}\nResult: {result}\n"
        "Is this result good enough? Reply exactly 'OK', or 'REVISE: <better instruction>'.",
    ).strip()


def run(goal: str) -> str:
    client = get_client()
    steps = make_plan(client, goal)
    print("PLAN:")
    for step in steps:
        print("  -", step)

    notes: list[str] = []
    for i, step in enumerate(steps, start=1):
        notes_text = "\n".join(notes)
        result = run_step(client, goal, step, notes_text)
        verdict = reflect(client, goal, result)

        # Reflection: retry with the critic's instruction, but only a limited number of times.
        for _ in range(MAX_REVISIONS):
            if verdict.startswith("OK"):
                break
            result = run_step(client, goal, verdict.removeprefix("REVISE:").strip(), notes_text)
            verdict = reflect(client, goal, result)

        notes.append(f"Step {i} ({step}): {result}")
        print(f"step {i} done")

    return chat(client, "Combine these notes into one short final answer.\n\n" + "\n".join(notes))


if __name__ == "__main__":
    print(run("Explain to a beginner what an AI agent is, with one example."))
