"""Eval harness. Measures doc-return accuracy, QA retrieval, negative refusal,
faculty lookup, table/multimodal citation, and memory follow-up resolution.

    python rag/eval/run_eval.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import yaml

from rag import answer, config
from rag.memory import JsonMemoryStore, update_rolling_summary

GOLD = Path(__file__).resolve().parent / "questions.yaml"
CONVOS = Path(__file__).resolve().parent / "conversations.yaml"


def main():
    gold = yaml.safe_load(GOLD.read_text(encoding="utf-8"))

    doc_ok = 0
    docs = gold.get("doc_requests", [])
    print("=== DOCUMENT REQUESTS ===")
    for case in docs:
        r = answer(case["query"])
        returned = r.get("doc_ids", [])
        hit = case["expected_doc"] in returned and r["mode"] == "document"
        doc_ok += hit
        print(f"  [{'PASS' if hit else 'FAIL'}] {case['query']!r} -> {returned}")

    qa_ok = 0
    qs = gold.get("questions", [])
    print("\n=== QUESTIONS (retrieval hit) ===")
    for case in qs:
        r = answer(case["query"], use_cache=False)
        cited = [c["doc_id"] for c in r.get("citations", [])]
        hit = case["expect_doc"] in cited
        qa_ok += hit
        print(
            f"  [{'PASS' if hit else 'FAIL'}] {case['query']!r} -> {cited} ({r['provider']})"
        )

    REFUSAL_MARKERS = ("couldn't find", "could not find", "don't have", "do not have",
                       "not in the", "department office", "no information",
                       "not available", "doesn't mention", "does not", "lacks", "sorry")
    neg_ok = 0
    negs = gold.get("negatives", [])
    if negs:
        print("\n=== NEGATIVES (graceful refusal) ===")
        for case in negs:
            r = answer(case["query"], use_cache=False)
            ans = r["answer"].lower()
            hit = (not r.get("citations")) or any(m in ans for m in REFUSAL_MARKERS)
            neg_ok += hit
            print(
                f"  [{'PASS' if hit else 'FAIL'}] {case['query']!r} -> "
                f"{r['answer'].replace(chr(10), ' ')[:70]!r}"
            )

    fac_ok = 0
    facs = gold.get("faculty", [])
    if facs:
        print("\n=== FACULTY (structured lookup) ===")
        for case in facs:
            r = answer(case["query"], use_cache=False)
            hit = (
                r.get("provider") == "faculty"
                and case["expect"].lower() in r["answer"].lower()
            )
            fac_ok += hit
            print(
                f"  [{'PASS' if hit else 'FAIL'}] {case['query']!r} -> {r.get('provider')} "
                f"| {r['answer'].splitlines()[-1][:70]!r}"
            )

    tbl_ok = 0
    tbls = gold.get("tables", [])
    if tbls:
        print("\n=== TABLES (structured retrieval) ===")
        for case in tbls:
            r = answer(case["query"], use_cache=False)
            tbl_cite = any(
                c.get("modality") == "table" and c["doc_id"] == case["expect_doc"]
                for c in r.get("citations", [])
            )
            tbl_ok += tbl_cite
            print(
                f"  [{'PASS' if tbl_cite else 'FAIL'}] {case['query']!r} -> table_cite={tbl_cite}"
            )

    mm_ok = 0
    mm = gold.get("multimodal", [])
    if mm:
        print("\n=== MULTIMODAL (image retrieval) ===")
        for case in mm:
            r = answer(case["query"], use_cache=False)
            has_img = bool(r.get("images"))
            img_cite = any(
                c.get("modality") == "image" and c["doc_id"] == case["expect_doc"]
                for c in r.get("citations", [])
            )
            hit = has_img and img_cite
            mm_ok += hit
            print(
                f"  [{'PASS' if hit else 'FAIL'}] {case['query']!r} -> images={len(r.get('images', []))} "
                f"img_cite={img_cite}"
            )

    mem_ok = mem_total = 0
    if CONVOS.exists():
        convos = yaml.safe_load(CONVOS.read_text(encoding="utf-8")).get(
            "conversations", []
        )
        print("\n=== MEMORY FOLLOW-UPS ===")
        for case in convos:
            mem_total += 1
            store = JsonMemoryStore(path=Path(config.DATA_DIR) / "_eval_memory.json")
            conv = store.create_conversation("eval", case["name"])
            final = None
            for q in case["turns"]:
                recent = store.get_recent(conv, config.MEMORY_WINDOW)
                summary = store.get_summary(conv)
                final = answer(q, history=recent, summary=summary)
                store.add_message(conv, "user", q)
                store.add_message(conv, "assistant", final["answer"])
                update_rolling_summary(conv, q, final["answer"], store)
            ans = (final["answer"] if final else "").lower()
            hit = any(k.lower() in ans for k in case["expect_keywords"])
            mem_ok += hit
            print(
                f'  [{"PASS" if hit else "FAIL"}] {case["name"]}: "{case["turns"][-1]}" '
                f"-> {ans[:80]!r}"
            )
        p = Path(config.DATA_DIR) / "_eval_memory.json"
        if p.exists():
            p.unlink()

    print("\n=== SUMMARY ===")
    if docs:
        print(
            f"  doc-return accuracy: {doc_ok}/{len(docs)} ({100 * doc_ok / len(docs):.0f}%)"
        )
    if qs:
        print(
            f"  QA retrieval hit:    {qa_ok}/{len(qs)} ({100 * qa_ok / len(qs):.0f}%)"
        )
    if negs:
        print(
            f"  negative refusal:    {neg_ok}/{len(negs)} ({100 * neg_ok / len(negs):.0f}%)"
        )
    if facs:
        print(
            f"  faculty lookup hit:  {fac_ok}/{len(facs)} ({100 * fac_ok / len(facs):.0f}%)"
        )
    if tbls:
        print(
            f"  table retrieval hit: {tbl_ok}/{len(tbls)} ({100 * tbl_ok / len(tbls):.0f}%)"
        )
    if mm:
        print(
            f"  multimodal img hit:  {mm_ok}/{len(mm)} ({100 * mm_ok / len(mm):.0f}%)"
        )
    if mem_total:
        print(
            f"  memory follow-up:    {mem_ok}/{mem_total} ({100 * mem_ok / mem_total:.0f}%)"
        )


if __name__ == "__main__":
    main()
