"""Part D -- Support Copilot: prompts, validation, retrieval (tasks 1-4). Task 5 is copilot.py.

Run from the repository root (after Parts A-C):
    python src/part_d_llm.py

Every language-model call goes through llm_client.call_llm, which uses the offline mock_llm.py by default.
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                 # llm_client.py and mock_llm.py live at the repository root
import mock_llm  # noqa: E402
import llm_client  # noqa: E402
from llm_client import LLMError, call_llm, llm_runnable  # noqa: E402

OUT = ROOT / "outputs"
RAW = ROOT / "data" / "raw"


def check(name, ours, ref, tol=None):
    """Print PASS/FAIL for a reference checkpoint (exact, or within tol)."""
    ok = ours == ref if tol is None else abs(ours - ref) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: ours {ours!r} | reference {ref!r}{'' if tol is None else f' ± {tol}'}")
    return ok


def fresh_run() -> None:
    """Start an independent run: restart the mock's call counter and the client's counters."""
    mock_llm.reset()
    llm_client.reset_stats()


# ---------------------------------------------------------------------------------------------- task 1
def task1_client_demos() -> None:
    """D1 -- (a) 401 and 404 without retry, (b) finish_reason 'length', (c) no memory, (d) rate-limit recovery."""
    print("## D1. A reliable client for the chat API\n")
    hello = [{"role": "user", "content": "Hello"}]

    # (a) errors that must not be retried
    for label, kwargs, ref in (("no Authorization header", {"api_key": ""}, 401),
                               ("wrong URL", {"url": mock_llm.URL + "/wrong"}, 404)):
        fresh_run()
        try:
            call_llm(hello, **kwargs)
            status, msg = 200, "no error"
        except LLMError as e:
            status, msg = e.status_code, str(e)
        print(f"(a) {label}: status {status} -> {msg}  (calls to post: {llm_client.STATS['posts']})")
        check(f"(a) {label}", status, ref)
        check(f"(a) {label}: not retried", llm_client.STATS["posts"], 1)

    # (b) a reply cut off by max_tokens
    fresh_run()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        text = call_llm(hello, max_tokens=3)
    print(f"\n(b) max_tokens=3: text {text!r}, finish_reason {llm_client.LAST['finish_reason']!r}")
    print(f"    client warning: {caught[0].message if caught else 'none'}")
    check("(b) finish_reason", llm_client.LAST["finish_reason"], "length")

    # (c) the model has no memory: the conversation lives only in the messages list we send
    fresh_run()
    alone = call_llm([{"role": "user", "content": "What is my name?"}])
    with_history = call_llm([{"role": "user", "content": "My name is Asha."},
                             {"role": "assistant", "content": "Nice to meet you, Asha."},
                             {"role": "user", "content": "What is my name?"}])
    print(f"\n(c) 'What is my name?' alone            -> {alone!r}")
    print(f"    same question after the earlier turns -> {with_history!r}")
    check("(c) no memory", alone, "I do not know your name.")
    check("(c) earlier turns in the messages list", with_history, "Your name is Asha.")

    # (d) 30 calls: every 9th post is rate limited; the retry recovers
    fresh_run()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Simple call {i + 1}"}])
    s = llm_client.STATS
    print(f"\n(d) 30 calls: rate-limited responses {s['rate_limited']}, recovered by retry {s['recovered']}, "
          f"calls to post {s['posts']} (mock counter {mock_llm._state['calls']})")
    check("(d) rate-limited responses", s["rate_limited"], 3)
    check("(d) recovered by retry", s["recovered"], 3)
    check("(d) total calls to post", s["posts"], 33)


# ---------------------------------------------------------------------------------------------- task 2
LABELS = ["billing", "signal", "plan_change", "cancellation"]
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk assistant for a satellite TV and broadband provider. "
          "Your task is to read one customer ticket and assign it to exactly one category. "
          "The allowed labels are: billing, signal, plan_change, cancellation. "
          "Respond with only the label, written exactly as above, and nothing else. "
          "Do not create new labels; if a ticket mentions several topics, choose the customer's main request.")


def few_shot_prompt(examples: pd.DataFrame) -> str:
    """The strong prompt plus every labelled example as 'Ticket: <text>' / 'Label: <label>' lines."""
    shots = "\n\n".join(f"Ticket: {r.text}\nLabel: {r.label}" for r in examples.itertuples())
    return f"{STRONG}\n\nExamples:\n\n{shots}"


def classify(tickets: pd.DataFrame, system: str) -> tuple[list[str], int]:
    """Run every ticket through prompt | llm_runnable | StrOutputParser() after a fresh reset.
    Returns the outputs and the number of rate-limited calls the client recovered from."""
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", "{ticket}")])
    chain = prompt | llm_runnable | StrOutputParser()     # llm_runnable: plain function, prompt value -> text
    fresh_run()
    outputs = [chain.invoke({"ticket": t}).strip() for t in tickets["text"]]
    return outputs, llm_client.STATS["recovered"]


def task2_classify() -> None:
    """D2 -- weak vs strong zero-shot vs few-shot prompts on the 146 readable tickets."""
    print("\n## D2. Prompt design and few-shot classification\n")
    tickets = pd.read_csv(RAW / "tickets.csv")
    readable = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
    examples = pd.read_csv(RAW / "few_shot_examples.csv")
    print(f"readable tickets: {len(readable)} (dropped {len(tickets) - len(readable)} '...' tickets); "
          f"few-shot examples: {len(examples)}\n")

    results, rows = {}, []
    for name, system in (("weak", WEAK), ("zero_shot", STRONG), ("few_shot", few_shot_prompt(examples))):
        outputs, recovered = classify(readable, system)
        results[name] = outputs
        valid = sum(o in LABELS for o in outputs)
        correct = sum(o == t for o, t in zip(outputs, readable["true_category"]))
        rows.append((name, len(outputs), valid, correct, round(100 * correct / len(outputs), 2), recovered))
    print(pd.DataFrame(rows, columns=["prompt", "tickets", "valid labels", "correct", "accuracy %",
                                      "rate limits recovered"]).to_string(index=False))
    print(f"\nexample weak-prompt output: {results['weak'][0]!r}")
    check("weak: valid labels", rows[0][2], 0)
    check("zero-shot: valid / correct", (rows[1][2], rows[1][3]), (146, 123))
    check("zero-shot: accuracy %", rows[1][4], 84.25)
    check("few-shot: valid / correct", (rows[2][2], rows[2][3]), (146, 142))
    check("few-shot: accuracy %", rows[2][4], 97.26)
    check("rate limits recovered per run", tuple(r[5] for r in rows), (18, 18, 18))

    out = readable[["ticket_id", "true_category"]].assign(zero_shot=results["zero_shot"], few_shot=results["few_shot"])
    out.to_csv(OUT / "ticket_classification.csv", index=False)
    print(f"\nwrote outputs/ticket_classification.csv: {len(out)} rows, columns {list(out.columns)}")

    wrong = readable.assign(few_shot=results["few_shot"])
    wrong = wrong[wrong["few_shot"] != wrong["true_category"]]
    print("\ntickets few-shot still gets wrong:")
    for r in wrong.itertuples():
        print(f"  {r.ticket_id} true={r.true_category} few_shot={r.few_shot}: {r.text}")
    check("few-shot errors", len(wrong), 4)
    print("\nfew-shot confusion matrix (rows: true, columns: predicted)")
    print(pd.crosstab(out["true_category"], out["few_shot"]).to_string())


def main() -> None:
    OUT.mkdir(exist_ok=True)
    task1_client_demos()
    task2_classify()


if __name__ == "__main__":
    main()
