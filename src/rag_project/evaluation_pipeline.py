"""
Evaluation pipeline for the RAG graph, scored with DeepEval (v4.x).

Run from the project root:
    uv run python -m rag_project.evaluation_pipeline --out eval_runs/run1

Stages
  1. Run the graph on every turn (multi-turn cases share one thread) and save graph_outputs.jsonl
  2. Deterministic checks: validation routing, keyword recall, latency
  3. DeepEval metrics on every answered turn:
       answer_relevancy, faithfulness, contextual_relevancy, contextual_precision,
       contextual_recall, correctness (GEval), rewrite_quality (GEval, follow-ups only)
  4. DeepEval conversation metrics on all-valid multi-turn cases:
       turn_relevancy, conversation_completeness

Useful flags
  --metrics faithfulness,correctness   only run some DeepEval metrics ("none" skips DeepEval)
  --limit 10                           score only the first 10 answered turns (cheap smoke run)
  --tag multi_turn                     only run cases with this tag
  --from-results eval_runs/run1/graph_outputs.jsonl
                                       skip the graph run, just re-score saved outputs
  --judge-model <openrouter/model>     judge model (or set JUDGE_MODEL); use a strong one
"""
import argparse
import asyncio
import inspect
import json
import os
import re
import time
import uuid
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Optional, Type

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # noqa: E402

from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    ConversationCompletenessMetric,
    FaithfulnessMetric,
    GEval,
    TurnRelevancyMetric,
)
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import (  # noqa: E402
    ConversationalTestCase,
    LLMTestCase,
    SingleTurnParams,
    Turn,
)
from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from .agent import graph, get_llm, format_context, NOT_ALLOWED_MSG  # noqa: E402

JUDGE_RETRIES = 3

# --------------------------------------------------------------------------- #
# Metric registry
# --------------------------------------------------------------------------- #
THRESHOLDS = {
    "answer_relevancy": 0.7,
    "faithfulness": 0.7,
    "contextual_relevancy": 0.5,
    "contextual_precision": 0.5,
    "contextual_recall": 0.5,
    "correctness": 0.7,
    "rewrite_quality": 0.7,
    "turn_relevancy": 0.7,
    "conversation_completeness": 0.7,
}
SINGLE_TURN = [
    "answer_relevancy",
    "faithfulness",
    "contextual_relevancy",
    "contextual_precision",
    "contextual_recall",
    "correctness",
    "rewrite_quality",
]
CONVERSATION = ["turn_relevancy", "conversation_completeness"]
NEEDS_CONTEXT = {"faithfulness", "contextual_relevancy", "contextual_precision", "contextual_recall"}
NEEDS_REFERENCE = {"contextual_precision", "contextual_recall", "correctness"}
SHORT = {
    "answer_relevancy": "relev",
    "faithfulness": "faith",
    "contextual_relevancy": "ctx_rel",
    "contextual_precision": "ctx_prec",
    "contextual_recall": "ctx_rec",
    "correctness": "correct",
    "rewrite_quality": "rewrite",
    "turn_relevancy": "turn_rel",
    "conversation_completeness": "conv_comp",
}

TEXT_KEYS = ("docs", "page_content", "content", "text", "chunk", "document", "snippet", "summary", "abstract")
LABEL_KEYS = ("source", "title", "url")


# --------------------------------------------------------------------------- #
# Judge model (OpenRouter via LangChain) for DeepEval
# --------------------------------------------------------------------------- #
def _to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def _extract_json(text: str):
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


class LangChainJudge(DeepEvalBaseLLM):
    """Lets DeepEval use any LangChain chat model as its judge.

    Tries native structured output first, then falls back to plain-JSON prompting,
    since free OpenRouter models are unreliable at tool-calling.
    """

    def __init__(self, chat, name: str):
        self.chat = chat
        self._name = name
        self._structured_cache = {}
        super().__init__(name)

    def load_model(self):
        return self.chat

    def get_model_name(self, *args, **kwargs) -> str:
        return self._name

    def _text(self, prompt: str) -> str:
        runnable = self.chat.with_retry(stop_after_attempt=JUDGE_RETRIES, wait_exponential_jitter=True)
        return _to_text(runnable.invoke(prompt).content)

    def _structured(self, schema):
        if schema not in self._structured_cache:
            self._structured_cache[schema] = self.chat.with_structured_output(schema).with_retry(
                stop_after_attempt=2, wait_exponential_jitter=True
            )
        return self._structured_cache[schema]

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        if schema is None:
            return self._text(prompt)
        try:
            out = self._structured(schema).invoke(prompt)
            if isinstance(out, schema):
                return out
        except Exception:
            pass  # fall through to plain JSON
        text = self._text(
            f"{prompt}\n\nReturn ONLY a valid JSON object matching this JSON schema. "
            f"No markdown, no commentary.\n{json.dumps(schema.model_json_schema())}"
        )
        data = _extract_json(text)
        if data is not None:
            try:
                return schema.model_validate(data)
            except Exception:
                pass
        return text  # DeepEval will try to parse it and raise a clear error if it can't

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None):
        return await asyncio.to_thread(self.generate, prompt, schema)


def build_judge(model_override: Optional[str]) -> LangChainJudge:
    from .config import get_settings

    settings = get_settings()
    # --judge-model / JUDGE_MODEL take precedence over the settings default.
    name = model_override or os.environ.get("JUDGE_MODEL") or settings.judge_model
    if name:
        chat = ChatOpenAI(
            model=name,
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key or os.environ["OPENROUTER_API_KEY"],
            temperature=0,
        )
    else:
        chat = get_llm()
        name = getattr(chat, "model_name", "app-llm")
        print("WARNING: judging with the same model that generates the answers; "
              "scores will be biased. Set JUDGE_MODEL or --judge-model.")
    return LangChainJudge(chat, name)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def to_context_list(context) -> list:
    """Graph context (List[dict]) -> list[str] for DeepEval's retrieval_context.
    Edit TEXT_KEYS / LABEL_KEYS if your retriever uses different field names."""
    if not context:
        return []
    if isinstance(context, str):
        return [context]
    out = []
    for item in context:
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            text = next((str(item[k]) for k in TEXT_KEYS if item.get(k)), None)
            if text is None:
                text = json.dumps(item, default=str)
            else:
                label = next((str(item[k]) for k in LABEL_KEYS if item.get(k)), None)
                if label:
                    text = f"[{label}] {text}"
        else:
            text = str(item)
        if text.strip():
            out.append(text)
    return out


def keyword_recall(context, keywords) -> Optional[float]:
    if not keywords:
        return None
    text = format_context(context).lower()
    return mean(1.0 if k.lower() in text else 0.0 for k in keywords)


def avg(xs, nd=3):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), nd) if xs else None


def pct(sorted_xs, p):
    if not sorted_xs:
        return None
    return round(sorted_xs[min(len(sorted_xs) - 1, int(len(sorted_xs) * p))], 2)


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, default=str) for r in rows))


def is_scorable(row) -> bool:
    """Turn where the graph should have answered and did."""
    return row["error"] is None and row["expect_valid"] and bool(row["valid_query"]) and bool(row["response"])


# --------------------------------------------------------------------------- #
# Stage 1: run the graph
# --------------------------------------------------------------------------- #
def run_turn(thread_id: str, query: str) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    start = time.perf_counter()
    try:
        res = asyncio.run(
            graph.ainvoke(
                {"users_query": query, "messages": [HumanMessage(content=query)]},
                config=config,
            )
        )
        return {
            "error": None,
            "latency": time.perf_counter() - start,
            "valid_query": res.get("valid_query"),
            "standalone_query": res.get("standalone_query"),
            "context": res.get("context"),
            "response": res.get("response", ""),
            "source": res.get("source", ""),
        }
    except Exception as e:
        return {
            "error": f"{type(e).__name__}: {e}",
            "latency": time.perf_counter() - start,
            "valid_query": None,
            "standalone_query": None,
            "context": None,
            "response": "",
            "source": "",
        }


def run_graph(dataset, sleep: float):
    run_id = uuid.uuid4().hex[:8]
    rows = []
    for case in dataset:
        thread_id = f"eval-{run_id}-{case['id']}"  # one thread per case, shared by its turns
        for i, turn in enumerate(case["turns"]):
            out = run_turn(thread_id, turn["query"])
            row = {
                "case_id": case["id"],
                "turn": i,
                "tags": case.get("tags", []),
                "query": turn["query"],
                "expect_valid": turn["expect_valid"],
                "reference_answer": turn.get("reference_answer"),
                "expected_keywords": turn.get("expected_keywords"),
                **out,
            }
            if is_scorable(row):
                row["keyword_recall"] = keyword_recall(out["context"], turn.get("expected_keywords"))
            rows.append(row)
            status = "ERR" if out["error"] else ("ok" if out["valid_query"] == turn["expect_valid"] else "MISROUTE")
            print(f"[{status:8}] {case['id']}#{i}  {turn['query'][:70]}")
            if sleep:
                time.sleep(sleep)
    return rows


# --------------------------------------------------------------------------- #
# Stage 2: DeepEval scoring
# --------------------------------------------------------------------------- #
def make_metric(name: str, judge):
    common = dict(model=judge, threshold=THRESHOLDS[name], async_mode=False)
    P = SingleTurnParams
    if name == "answer_relevancy":
        return AnswerRelevancyMetric(include_reason=True, **common)
    if name == "faithfulness":
        return FaithfulnessMetric(include_reason=True, **common)
    if name == "contextual_relevancy":
        return ContextualRelevancyMetric(include_reason=True, **common)
    if name == "contextual_precision":
        return ContextualPrecisionMetric(include_reason=True, **common)
    if name == "contextual_recall":
        return ContextualRecallMetric(include_reason=True, **common)
    if name == "correctness":
        return GEval(
            name="Correctness",
            evaluation_params=[P.INPUT, P.ACTUAL_OUTPUT, P.EXPECTED_OUTPUT],
            criteria=(
                "Check whether the actual output is factually consistent with the expected output "
                "and answers the input. Penalize contradictions and missing key facts from the "
                "expected output. Do not penalize extra detail that is correct."
            ),
            **common,
        )
    if name == "rewrite_quality":
        return GEval(
            name="Query rewrite quality",
            evaluation_params=[P.INPUT, P.ACTUAL_OUTPUT],
            criteria=(
                "The input is a conversation followed by the user's latest message. The actual output "
                "is that latest message rewritten as a standalone search query. A good rewrite: is fully "
                "understandable without the conversation, resolves pronouns and references using the "
                "conversation, keeps the user's original intent, and neither adds new requests nor "
                "answers the question."
            ),
            **common,
        )
    if name == "turn_relevancy":
        return TurnRelevancyMetric(include_reason=True, **common)
    if name == "conversation_completeness":
        return ConversationCompletenessMetric(include_reason=True, **common)
    raise ValueError(name)


def measure(metric, test_case) -> dict:
    try:
        params = inspect.signature(metric.measure).parameters
    except (TypeError, ValueError):
        params = {}
    kwargs = {"_show_indicator": False} if "_show_indicator" in params else {}
    metric.measure(test_case, **kwargs)
    return {
        "score": metric.score,
        "success": bool(metric.is_successful()),
        "reason": getattr(metric, "reason", None),
        "error": None,
    }


def safe_measure(name, judge, test_case) -> dict:
    try:
        return measure(make_metric(name, judge), test_case)
    except Exception as e:
        return {"score": None, "success": None, "reason": None, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def history_text(prior, latest: str) -> str:
    lines = []
    for p in prior:
        lines.append(f"User: {p['query']}")
        lines.append(f"Assistant: {p['response'][:500]}")
    return "Conversation so far:\n" + "\n".join(lines) + f"\n\nLatest user message: {latest}"


def score_rows(rows, wanted, judge, limit, sleep, out_dir: Path):
    wanted_single = [m for m in SINGLE_TURN if m in wanted]
    if not wanted_single:
        return
    by_case = defaultdict(list)
    for r in rows:
        by_case[r["case_id"]].append(r)
    for rs in by_case.values():
        rs.sort(key=lambda r: r["turn"])

    todo = [r for r in rows if is_scorable(r)]
    if limit:
        todo = todo[:limit]
    print(f"\nScoring {len(todo)} answered turns with DeepEval "
          f"({', '.join(wanted_single)}). Each metric makes several judge calls per turn, so this is slow.\n")

    for n, row in enumerate(todo, 1):
        ctx = to_context_list(row.get("context"))
        question = row.get("standalone_query") or row["query"]
        reference = row.get("reference_answer") or None
        test_case = LLMTestCase(
            input=question,
            actual_output=row["response"],
            expected_output=reference,
            retrieval_context=ctx or None,
        )
        results = {}
        for name in wanted_single:
            if name == "rewrite_quality":
                if row["turn"] == 0 or not row.get("standalone_query"):
                    continue  # nothing to resolve on the first turn
                prior = by_case[row["case_id"]][: row["turn"]]
                tc = LLMTestCase(
                    input=history_text(prior, row["query"]),
                    actual_output=row["standalone_query"],
                )
                results[name] = safe_measure(name, judge, tc)
            elif name in NEEDS_CONTEXT and not ctx:
                results[name] = {"skipped": "empty retrieval context"}
            elif name in NEEDS_REFERENCE and not reference:
                results[name] = {"skipped": "no reference_answer in dataset"}
            else:
                results[name] = safe_measure(name, judge, test_case)
            if sleep:
                time.sleep(sleep)
        row["metrics"] = results
        shown = " ".join(
            f"{SHORT[k]}={v['score']:.2f}" if v.get("score") is not None else f"{SHORT[k]}=--"
            for k, v in results.items()
        )
        print(f"[{n}/{len(todo)}] {row['case_id']}#{row['turn']}  {shown}")
        write_jsonl(out_dir / "results.jsonl", rows)  # incremental save


def score_conversations(rows, wanted, judge, limit=0):
    wanted_conv = [m for m in CONVERSATION if m in wanted]
    if not wanted_conv:
        return []
    by_case = defaultdict(list)
    for r in rows:
        by_case[r["case_id"]].append(r)
    conv_rows = []
    for case_id, rs in by_case.items():
        rs.sort(key=lambda r: r["turn"])
        if len(rs) < 2 or not all(is_scorable(r) for r in rs):
            continue  # only fully-answered multi-turn cases (rejections would be unfairly penalised)
        if limit and len(conv_rows) >= limit:
            break
        turns = []
        for r in rs:
            turns.append(Turn(role="user", content=r["query"]))
            turns.append(Turn(role="assistant", content=r["response"]))
        tc = ConversationalTestCase(turns=turns)
        results = {name: safe_measure(name, judge, tc) for name in wanted_conv}
        conv_rows.append({"case_id": case_id, "tags": rs[0]["tags"], "metrics": results})
        shown = " ".join(
            f"{SHORT[k]}={v['score']:.2f}" if v.get("score") is not None else f"{SHORT[k]}=--"
            for k, v in results.items()
        )
        print(f"[conv] {case_id}  {shown}")
    return conv_rows


# --------------------------------------------------------------------------- #
# Summary + reports
# --------------------------------------------------------------------------- #
def metric_stats(items):
    """items: list of metric-result dicts for one metric."""
    scored = [m for m in items if m.get("score") is not None]
    return {
        "n": len(scored),
        "mean": avg([m["score"] for m in scored]),
        "pass_rate": avg([m["success"] for m in scored]),
        "errors": sum(1 for m in items if m.get("error")),
        "skipped": sum(1 for m in items if m.get("skipped")),
    }


def aggregate(rows, conv_rows):
    ok = [r for r in rows if r["error"] is None]
    all_metrics = defaultdict(list)
    for r in rows:
        for k, v in r.get("metrics", {}).items():
            all_metrics[k].append(v)
    for c in conv_rows:
        for k, v in c["metrics"].items():
            all_metrics[k].append(v)
    return {
        "turns": len(rows),
        "validation_accuracy": avg([r["valid_query"] == r["expect_valid"] for r in ok]),
        "deepeval": {k: metric_stats(v) for k, v in all_metrics.items()},
    }


def summarize(rows, conv_rows):
    ok = [r for r in rows if r["error"] is None]
    pos = [r for r in ok if r["expect_valid"]]
    neg = [r for r in ok if not r["expect_valid"]]
    answered = [r for r in pos if r["valid_query"]]
    latencies = sorted(r["latency"] for r in ok)

    base = aggregate(rows, conv_rows)
    tags = sorted({t for r in rows for t in r["tags"]})
    by_tag = {}
    for t in tags:
        sub_rows = [r for r in rows if t in r["tags"]]
        sub_conv = [c for c in conv_rows if t in c["tags"]]
        a = aggregate(sub_rows, sub_conv)
        by_tag[t] = {
            "turns": a["turns"],
            "validation_accuracy": a["validation_accuracy"],
            "metric_means": {k: v["mean"] for k, v in a["deepeval"].items()},
        }

    return {
        "turns_total": len(rows),
        "errors": len(rows) - len(ok),
        "validation": {
            "accuracy": base["validation_accuracy"],
            "in_scope_recall": avg([r["valid_query"] is True for r in pos]),  # low = false rejections
            "out_of_scope_recall": avg([r["valid_query"] is False for r in neg]),  # low = scope leaks
            "rejection_msg_rate": avg(
                [NOT_ALLOWED_MSG.lower().rstrip(".") in r["response"].lower()
                 for r in neg if r["valid_query"] is False]
            ),
        },
        "retrieval_sanity": {
            "keyword_recall": avg([r.get("keyword_recall") for r in answered]),
            "empty_context_rate": avg([not to_context_list(r.get("context")) for r in answered]),
            "source_given_rate": avg([bool((r.get("source") or "").strip()) for r in answered]),
        },
        "deepeval": base["deepeval"],
        "by_tag": by_tag,
        "latency_sec": {"mean": avg(latencies), "p50": pct(latencies, 0.5), "p95": pct(latencies, 0.95)},
    }


def print_summary(s):
    print("\n" + "=" * 72)
    v = s["validation"]
    print(f"Turns: {s['turns_total']}   Errors: {s['errors']}")
    print(f"Validation  acc={v['accuracy']}  in-scope recall={v['in_scope_recall']}  "
          f"out-of-scope recall={v['out_of_scope_recall']}  rejection msg={v['rejection_msg_rate']}")
    r = s["retrieval_sanity"]
    print(f"Sanity      keyword recall={r['keyword_recall']}  empty context={r['empty_context_rate']}  "
          f"source given={r['source_given_rate']}")
    if s["deepeval"]:
        print(f"\n{'DeepEval metric':28}{'n':>5}{'mean':>8}{'pass%':>8}{'err':>5}{'skip':>6}")
        for k, m in s["deepeval"].items():
            pr = f"{m['pass_rate'] * 100:.0f}" if m["pass_rate"] is not None else "--"
            mean_ = f"{m['mean']:.2f}" if m["mean"] is not None else "--"
            print(f"{k:28}{m['n']:>5}{mean_:>8}{pr:>8}{m['errors']:>5}{m['skipped']:>6}")
    print(f"\nLatency (s)  mean={s['latency_sec']['mean']}  p50={s['latency_sec']['p50']}  p95={s['latency_sec']['p95']}")
    print("\nBy tag:")
    for t, a in s["by_tag"].items():
        means = " ".join(f"{SHORT[k]}={m:.2f}" for k, m in a["metric_means"].items() if m is not None)
        print(f"  {t:14} turns={a['turns']:<3} val_acc={a['validation_accuracy']}  {means}")


def write_failures(path: Path, rows, conv_rows):
    lines = ["# Failures\n"]
    mis = [r for r in rows if r["error"] is None and r["valid_query"] != r["expect_valid"]]
    if mis:
        lines.append("## Misrouted by validation\n")
        for r in mis:
            lines.append(f"- `{r['case_id']}#{r['turn']}` expected_valid={r['expect_valid']} got={r['valid_query']}: {r['query']}")
        lines.append("")
    errs = [r for r in rows if r["error"]]
    if errs:
        lines.append("## Graph errors\n")
        for r in errs:
            lines.append(f"- `{r['case_id']}#{r['turn']}`: {r['error']}")
        lines.append("")
    bad = []
    for r in rows:
        for k, m in r.get("metrics", {}).items():
            if m.get("success") is False:
                bad.append((r, k, m))
    if bad:
        lines.append("## Failed DeepEval metrics\n")
        for r, k, m in sorted(bad, key=lambda x: (x[1], x[2]["score"] or 0)):
            lines.append(f"### {k} = {m['score']:.2f}  `{r['case_id']}#{r['turn']}`")
            lines.append(f"- query: {r['query']}")
            if r.get("standalone_query") and r["standalone_query"] != r["query"]:
                lines.append(f"- standalone: {r['standalone_query']}")
            lines.append(f"- answer: {r['response'][:300]}")
            lines.append(f"- reason: {m.get('reason')}\n")
    for c in conv_rows:
        for k, m in c["metrics"].items():
            if m.get("success") is False:
                lines.append(f"### {k} = {m['score']:.2f}  conversation `{c['case_id']}`\n- reason: {m.get('reason')}\n")
    err_m = [(r, k, m) for r in rows for k, m in r.get("metrics", {}).items() if m.get("error")]
    if err_m:
        lines.append("## Judge errors (metric could not be computed)\n")
        for r, k, m in err_m[:30]:
            lines.append(f"- `{r['case_id']}#{r['turn']}` {k}: {m['error']}")
    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- #
def parse_metrics(arg: str):
    if arg == "all":
        return SINGLE_TURN + CONVERSATION
    if arg == "none":
        return []
    names = [m.strip() for m in arg.split(",") if m.strip()]
    unknown = [m for m in names if m not in THRESHOLDS]
    if unknown:
        raise SystemExit(f"Unknown metrics: {unknown}. Choose from: {list(THRESHOLDS)}")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(Path(__file__).with_name("eval_dataset.json")))
    ap.add_argument("--out", default="eval_runs/latest")
    ap.add_argument("--metrics", default="all")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N answered turns and N conversations")
    ap.add_argument("--tag", default=None, help="only cases with this tag")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between calls (rate limits)")
    ap.add_argument("--from-results", default=None, help="re-score a saved graph_outputs.jsonl / results.jsonl")
    ap.add_argument("--judge-model", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = parse_metrics(args.metrics)

    if args.from_results:
        rows = [json.loads(l) for l in Path(args.from_results).read_text().splitlines() if l.strip()]
        if args.tag:
            rows = [r for r in rows if args.tag in r["tags"]]
        for r in rows:
            r.pop("metrics", None)  # re-score from scratch
    else:
        dataset = json.loads(Path(args.dataset).read_text())
        if args.tag:
            dataset = [c for c in dataset if args.tag in c.get("tags", [])]
        rows = run_graph(dataset, args.sleep)
        write_jsonl(out_dir / "graph_outputs.jsonl", rows)  # saved before the slow scoring stage

    conv_rows = []
    if wanted:
        judge = build_judge(args.judge_model)
        try:
            score_rows(rows, wanted, judge, args.limit, args.sleep, out_dir)
            conv_rows = score_conversations(rows, wanted, judge, args.limit)
        except KeyboardInterrupt:
            print("\nInterrupted, summarising what was scored so far.")

    summary = summarize(rows, conv_rows)
    write_jsonl(out_dir / "results.jsonl", rows)
    (out_dir / "conversation_results.json").write_text(json.dumps(conv_rows, indent=2, default=str))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_failures(out_dir / "failures.md", rows, conv_rows)
    print_summary(summary)
    print(f"\nSaved to {out_dir}/  (summary.json, results.jsonl, failures.md)")


if __name__ == "__main__":
    main()