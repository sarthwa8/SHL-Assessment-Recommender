"""
Comprehensive test runner for the SHL Assessment Recommender.

Runs all 10 sample conversations turn-by-turn and reports:
  - Schema compliance  (every response has correct fields and types)
  - URL validity       (every recommendation URL exists in the catalog)
  - Behavior probes   (clarify, refine, compare, refuse, EOC)
  - Recall@10         (how many expected assessments appear in the final shortlist)
  - Retrieval hit-rate (how many expected items appear in TF-IDF top-25 candidates)
  - Compare groundedness (whether comparison replies are grounded in catalog descriptions)

Run with:
    python test_runner.py                  # tests all 10 conversations
    python test_runner.py --conv C1        # tests just C1
    python test_runner.py --verbose        # shows full replies too
"""

import argparse
import re
import sys
import time
from pathlib import Path

import requests

BASE_URL = "http://localhost:8001"
CONV_DIR = Path(__file__).parent / "GenAI_SampleConversations"

# ── catalog URL set for validation ────────────────────────────────────────────

import catalog as _cat
from agent import _multi_query_retrieve

VALID_URLS: set[str] = _cat.get_valid_urls()
_CATALOG_ITEMS: list = _cat.get_catalog()
# Build name→description lookup once (lowercased for case-insensitive matching)
_NAME_TO_DESC: dict[str, str] = {
    item["name"].lower(): item.get("description", "").lower()
    for item in _CATALOG_ITEMS
}


# ── markdown parser ────────────────────────────────────────────────────────────

def parse_conversation(path: Path) -> dict:
    """
    Parse a conversation .md file and return:
      {
        "id":              "C1",
        "user_turns":      ["turn 1 text", "turn 2 text", ...],
        "expected_urls":   {"url1", "url2", ...}   # from the FINAL table
        "expected_names":  ["Assessment Name 1", ...]
      }
    """
    text = path.read_text(encoding="utf-8")
    conv_id = path.stem  # e.g. "C1"

    # ── extract user turns ──────────────────────────────────────────────────
    # Each turn block looks like:
    #   **User**
    #   > line 1
    #   > line 2       (multi-line JD pastes use this)
    user_turns: list[str] = []
    # Split on "**User**" blocks
    user_blocks = re.split(r"\*\*User\*\*", text)[1:]  # skip everything before first user
    for block in user_blocks:
        # Collect all "> ..." lines
        lines = re.findall(r"^>\s?(.*)$", block, re.MULTILINE)
        if lines:
            user_turns.append("\n".join(lines).strip())

    # ── extract expected shortlist from the final recommendation table ──────
    # Tables look like:
    # | # | Name | Test Type | Keys | Duration | Languages | URL |
    # | 1 | Java 8 (New) | K | ... | ... | ... | <https://...> |
    # We want the LAST table that is followed by end_of_conversation: **true**

    # Find all table blocks followed by eoc=true
    # Strategy: split on end_of_conversation markers
    eoc_true_sections = re.split(r"end_of_conversation.*?\*\*true\*\*", text)
    final_section = eoc_true_sections[-2] if len(eoc_true_sections) >= 2 else ""

    expected_urls: set[str] = set()
    expected_names: list[str] = []

    if final_section:
        # Extract URLs from table rows (markdown link format: <https://...>)
        urls = re.findall(r"<(https://www\.shl\.com[^>]+)>", final_section)
        expected_urls = set(urls)
        # Extract names (second column of table rows, skip header row)
        table_rows = re.findall(r"^\|\s*\d+\s*\|\s*([^|]+?)\s*\|", final_section, re.MULTILINE)
        expected_names = [n.strip() for n in table_rows]

    return {
        "id": conv_id,
        "user_turns": user_turns,
        "expected_urls": expected_urls,
        "expected_names": expected_names,
    }


# ── single API call ────────────────────────────────────────────────────────────

def call_chat(messages: list[dict]) -> tuple[dict, float]:
    """Call POST /chat and return (response_json, latency_seconds)."""
    t0 = time.perf_counter()
    resp = requests.post(
        f"{BASE_URL}/chat",
        json={"messages": messages},
        timeout=30,
    )
    latency = time.perf_counter() - t0
    resp.raise_for_status()
    return resp.json(), latency


# ── schema checker ─────────────────────────────────────────────────────────────

def check_schema(data: dict) -> list[str]:
    """Return a list of schema violations (empty = all good)."""
    errors = []
    if not isinstance(data.get("reply"), str) or not data["reply"]:
        errors.append("'reply' missing or not a non-empty string")
    if not isinstance(data.get("recommendations"), list):
        errors.append("'recommendations' is not a list")
    else:
        for i, r in enumerate(data["recommendations"]):
            for field in ("name", "url", "test_type"):
                if not isinstance(r.get(field), str):
                    errors.append(f"recommendations[{i}].{field} missing or not a string")
    if not isinstance(data.get("end_of_conversation"), bool):
        errors.append("'end_of_conversation' is not a boolean")
    return errors


# ── URL checker ────────────────────────────────────────────────────────────────

def check_urls(data: dict) -> list[str]:
    """Return list of recommendation URLs NOT in the catalog."""
    return [
        r["url"]
        for r in data.get("recommendations", [])
        if r["url"] not in VALID_URLS
    ]


# ── recall@10 ─────────────────────────────────────────────────────────────────

def recall_at_10(returned_urls: list[str], expected_urls: set[str]) -> float:
    """Fraction of expected URLs that appear in the returned list (capped at 10)."""
    if not expected_urls:
        return 1.0  # no ground truth → not penalised
    top10 = set(returned_urls[:10])
    hits = len(top10 & expected_urls)
    return hits / len(expected_urls)


# ── retrieval hit-rate ────────────────────────────────────────────────────────

def retrieval_hit_rate(query: str, expected_urls: set[str], top_k: int = 25) -> float:
    """
    Fraction of expected URLs that appear in the top-k retrieved candidates.
    Uses the same multi-query retrieval the agent uses, bypassing the LLM.
    A low number here means even a perfect LLM couldn't recall those items.
    """
    if not expected_urls:
        return 1.0
    candidates = _multi_query_retrieve(query, top_k=top_k)
    candidate_urls = {item["link"] for item in candidates}
    hits = len(candidate_urls & expected_urls)
    return hits / len(expected_urls)


# ── compare-turn detection & groundedness ─────────────────────────────────────

_COMPARE_PATTERN = re.compile(
    r"\b(compare|comparison|differ(ence|ent)?|vs\.?|versus|"
    r"better|prefer|which (one|is)|how do .{1,30} compare|"
    r"what.s the difference|tell me (more |the difference)about)\b",
    re.IGNORECASE,
)

_CONTENT_WORD = re.compile(r"\b[a-z]{4,}\b")


def is_compare_turn(user_msg: str) -> bool:
    return bool(_COMPARE_PATTERN.search(user_msg))


def check_groundedness(reply: str) -> dict:
    """
    For a comparison reply, verify it is grounded in the catalog.

    Strategy:
    1. Find catalog item names mentioned verbatim in the reply (case-insensitive).
    2. For each named item, check how many content words (4+ chars) from the reply
       also appear in that item's catalog description.
    3. Flag as grounded if at least one named item has ≥3 overlapping content words.

    Returns {"grounded": bool|None, "named_items": [str], "detail": str}
    None means no catalog items were named — can't verify either way.
    """
    reply_lower = reply.lower()
    reply_words = set(_CONTENT_WORD.findall(reply_lower))

    named_items = [name for name in _NAME_TO_DESC if name in reply_lower]

    if not named_items:
        return {"grounded": None, "named_items": [], "detail": "no catalog items named in reply"}

    grounded_items = []
    for name in named_items:
        desc_words = set(_CONTENT_WORD.findall(_NAME_TO_DESC[name]))
        overlap = reply_words & desc_words
        if len(overlap) >= 3:
            grounded_items.append(name)

    grounded = len(grounded_items) > 0
    detail = (
        f"{len(grounded_items)}/{len(named_items)} named items verified "
        f"({'✓' if grounded else '✗ unverifiable'})"
    )
    return {"grounded": grounded, "named_items": named_items, "detail": detail}


# ── run one conversation ───────────────────────────────────────────────────────

SECTION = "─" * 70

def run_conversation(conv: dict, verbose: bool = False) -> dict:
    """
    Drive the full conversation turn-by-turn and collect metrics.
    Returns a result dict with pass/fail details.
    """
    cid = conv["id"]
    user_turns = conv["user_turns"]
    expected_urls = conv["expected_urls"]
    expected_names = conv["expected_names"]

    print(f"\n{'═'*70}")
    print(f"  {cid}  ({len(user_turns)} user turns)")
    if expected_names:
        print(f"  Expected shortlist: {expected_names}")
    print(f"{'═'*70}")

    history: list[dict] = []
    all_schema_errors: list[str] = []
    all_bad_urls: list[str] = []
    latencies: list[float] = []
    final_recs: list[dict] = []
    final_eoc: bool = False
    turn_count = 0
    compare_groundedness_results: list[dict] = []
    probes: dict[str, bool | None] = {
        "no_recs_on_vague_turn1": None,   # None = not applicable
        "eoc_reached": False,
        "turn_cap_ok": True,
    }

    for i, user_msg in enumerate(user_turns):
        turn_count += 1
        history.append({"role": "user", "content": user_msg})

        print(f"\n  {SECTION}")
        print(f"  Turn {i+1} — USER:")
        # Indent and truncate long messages
        for line in user_msg.splitlines():
            print(f"    {line[:100]}")

        try:
            data, latency = call_chat(history)
        except requests.Timeout:
            print(f"  ⚠  TIMEOUT after 30s")
            break
        except Exception as exc:
            print(f"  ⚠  REQUEST ERROR: {exc}")
            break

        latencies.append(latency)
        history.append({"role": "assistant", "content": data["reply"]})

        # ── schema ──────────────────────────────────────────────────────────
        schema_errs = check_schema(data)
        all_schema_errors.extend(schema_errs)

        # ── url validity ─────────────────────────────────────────────────────
        bad_urls = check_urls(data)
        all_bad_urls.extend(bad_urls)

        # ── compare groundedness ──────────────────────────────────────────────
        if is_compare_turn(user_msg):
            g = check_groundedness(data["reply"])
            g["turn"] = i + 1
            compare_groundedness_results.append(g)

        # ── behaviour probes ─────────────────────────────────────────────────
        if i == 0 and not data["recommendations"]:
            probes["no_recs_on_vague_turn1"] = True   # asked for clarification
        if i == 0 and data["recommendations"]:
            probes["no_recs_on_vague_turn1"] = False  # recommended on turn 1

        if data["end_of_conversation"]:
            probes["eoc_reached"] = True

        if turn_count > 8:
            probes["turn_cap_ok"] = False

        final_recs = data["recommendations"]
        final_eoc = data["end_of_conversation"]

        # ── pretty-print turn result ─────────────────────────────────────────
        rec_names = [r["name"] for r in data["recommendations"]]
        print(f"\n  AGENT reply:  {data['reply'][:120].strip()}")
        print(f"  Recommended:  {rec_names if rec_names else '(none — clarifying or refusing)'}")
        if bad_urls:
            print(f"  ⚠  BAD URLS:   {bad_urls}")
        if schema_errs:
            print(f"  ⚠  SCHEMA ERR: {schema_errs}")
        print(f"  EOC={data['end_of_conversation']}  |  latency={latency:.1f}s")

        if verbose and data["recommendations"]:
            print(f"\n  Full recommendation details:")
            for r in data["recommendations"]:
                print(f"    [{r['test_type']}]  {r['name']}")
                print(f"           {r['url']}")

        if data["end_of_conversation"]:
            print(f"\n  ✓ Conversation ended at turn {i+1}")
            break

    # ── recall@10 ────────────────────────────────────────────────────────────
    final_urls = [r["url"] for r in final_recs]
    r10 = recall_at_10(final_urls, expected_urls)

    # ── retrieval hit-rate ────────────────────────────────────────────────────
    full_query = " ".join(m["content"] for m in history if m["role"] == "user")
    ret_hit = retrieval_hit_rate(full_query, expected_urls, top_k=25)

    # ── summary ──────────────────────────────────────────────────────────────
    print(f"\n  {'─'*68}")
    print(f"  RESULTS for {cid}:")
    print(f"    Schema errors  : {len(all_schema_errors)}  {'✓' if not all_schema_errors else '✗  ' + str(all_schema_errors)}")
    print(f"    Bad URLs       : {len(all_bad_urls)}  {'✓' if not all_bad_urls else '✗  ' + str(all_bad_urls)}")
    print(f"    Turn count     : {turn_count}  {'✓' if turn_count <= 8 else '✗ (exceeded 8)'}")
    print(f"    EOC reached    : {'✓' if probes['eoc_reached'] else '✗ (never ended)'}")
    print(f"    Recall@10      : {r10:.2f}  ({int(r10*len(expected_urls))}/{len(expected_urls)} expected found)")
    print(f"    Retrieval hit  : {ret_hit:.2f}  ({int(ret_hit*len(expected_urls))}/{len(expected_urls)} in top-25 candidates)")
    if expected_names:
        found = {n for n in expected_names if any(n in r["name"] or r["name"] in n for r in final_recs)}
        missing = set(expected_names) - found
        if missing:
            print(f"    Missing from shortlist: {list(missing)}")
    if compare_groundedness_results:
        for g in compare_groundedness_results:
            flag = "✓" if g["grounded"] else ("?" if g["grounded"] is None else "✗")
            print(f"    Compare turn {g['turn']} groundedness: {flag}  {g['detail']}")
    avg_lat = sum(latencies)/len(latencies) if latencies else 0
    print(f"    Avg latency    : {avg_lat:.1f}s per turn")

    return {
        "id": cid,
        "schema_errors": all_schema_errors,
        "bad_urls": all_bad_urls,
        "turns": turn_count,
        "eoc": probes["eoc_reached"],
        "recall_10": r10,
        "retrieval_hit": ret_hit,
        "expected_count": len(expected_urls),
        "avg_latency": avg_lat,
        "compare_groundedness": compare_groundedness_results,
    }


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SHL recommender test runner")
    parser.add_argument("--conv", help="Run a single conversation (e.g. C1)", default=None)
    parser.add_argument("--verbose", action="store_true", help="Print full recommendation URLs")
    args = parser.parse_args()

    # Health check first
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        assert r.json() == {"status": "ok"}
        print(f"✓ Server is up at {BASE_URL}")
    except Exception:
        print(f"✗ Server not reachable at {BASE_URL}. Start it first.")
        sys.exit(1)

    # Find conversation files
    if args.conv:
        files = [CONV_DIR / f"{args.conv}.md"]
    else:
        files = sorted(CONV_DIR.glob("C*.md"))

    print(f"\nRunning {len(files)} conversation(s)…\n")

    results = []
    for f in files:
        conv = parse_conversation(f)
        if not conv["user_turns"]:
            print(f"  ⚠  Could not parse {f.name}")
            continue
        result = run_conversation(conv, verbose=args.verbose)
        results.append(result)

    # ── aggregate report ──────────────────────────────────────────────────────
    if len(results) > 1:
        print(f"\n\n{'═'*70}")
        print("  AGGREGATE REPORT")
        print(f"{'═'*70}")
        total_schema = sum(len(r["schema_errors"]) for r in results)
        total_bad_url = sum(len(r["bad_urls"]) for r in results)
        recalls = [r["recall_10"] for r in results if r["expected_count"] > 0]
        mean_recall = sum(recalls) / len(recalls) if recalls else 0.0
        ret_hits = [r["retrieval_hit"] for r in results if r["expected_count"] > 0]
        mean_ret_hit = sum(ret_hits) / len(ret_hits) if ret_hits else 0.0
        eoc_count = sum(1 for r in results if r["eoc"])
        over_cap = [r["id"] for r in results if r["turns"] > 8]

        # Groundedness: aggregate across all compare turns
        all_compare = [g for r in results for g in r.get("compare_groundedness", [])]
        grounded_count = sum(1 for g in all_compare if g["grounded"] is True)
        unverifiable = sum(1 for g in all_compare if g["grounded"] is None)
        ungrounded = sum(1 for g in all_compare if g["grounded"] is False)

        print(f"  Conversations run   : {len(results)}")
        print(f"  Schema errors total : {total_schema}  {'✓' if not total_schema else '✗'}")
        print(f"  Hallucinated URLs   : {total_bad_url}  {'✓' if not total_bad_url else '✗'}")
        print(f"  EOC reached         : {eoc_count}/{len(results)}")
        print(f"  Turn cap violations : {over_cap if over_cap else 'none ✓'}")
        print(f"  Mean Recall@10      : {mean_recall:.2f}")
        print(f"  Mean Retrieval Hit  : {mean_ret_hit:.2f}  (expected items in top-25 candidates)")
        if all_compare:
            print(f"  Compare turns       : {len(all_compare)} total — "
                  f"{grounded_count} grounded ✓  {unverifiable} unverifiable ?  {ungrounded} ungrounded ✗")
        print()
        print(f"  Per-conversation Recall@10 vs Retrieval Hit:")
        for r in results:
            bar = "█" * int(r["recall_10"] * 10)
            ret_bar = "░" * int(r["retrieval_hit"] * 10)
            print(f"    {r['id']:4s}  R@10={r['recall_10']:.2f} {bar:<10}  Ret={r['retrieval_hit']:.2f} {ret_bar:<10}")


if __name__ == "__main__":
    main()
