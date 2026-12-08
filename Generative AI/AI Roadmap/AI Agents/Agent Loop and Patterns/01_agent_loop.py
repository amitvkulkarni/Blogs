"""Module 1 - The agent loop: goal -> decide -> act -> observe -> repeat -> finish."""
import json

from common import BASIC_TOOL_FUNCS, BASIC_TOOLS, ask, get_client

MAX_STEPS = 6


def run_agent(goal: str) -> str:
    client = get_client()
    messages = [
        {"role": "system", "content": "You are a helpful agent. Use tools when they help."},
        {"role": "user", "content": goal},
    ]

    for step in range(1, MAX_STEPS + 1):
        # DECIDE: the model either asks for tools or gives a final answer.
        message = ask(client, messages, tools=BASIC_TOOLS).choices[0].message
        messages.append(message.model_dump(exclude_none=True))

        # FINISH: no tool requested means the model is done.
        if not message.tool_calls:
            return message.content

        for call in message.tool_calls:
            # ACT: run the requested tool locally.
            args = json.loads(call.function.arguments)
            result = BASIC_TOOL_FUNCS[call.function.name](**args)
            print(f"  step {step}: {call.function.name}({args}) -> {result}")
            # OBSERVE: feed the result back so the next decision can use it.
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})

    return "Stopped: reached the maximum number of steps."


if __name__ == "__main__":
    print(run_agent("How many words are in 'agents call tools in a loop', and what is 12 times 7?"))
