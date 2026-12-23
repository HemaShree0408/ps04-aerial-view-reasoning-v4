"""The full pipeline in three calls, shared by the API and the benchmark runner:

    guard(before, after)            -> guardrail result          (Stage 2)
    get_scene(before, after, id)    -> scene record, cached      (Stages 3-6)
    ask(scene, question, qid)       -> {"id", "answer", "region"} + details  (Stages 7-8)
"""
import time

from . import config, query_parser, reasoning, scene as scene_mod, tools, vlm


def guard(before, after, mode=None):
    """Returns {"status": "passed" | "rejected" | "unavailable" | "skipped", "allowed": bool, ...}.
    strict: block on rejection or VLM error.  warn: block only on rejection.  off: skip."""
    mode = (mode or config.GUARDRAIL_MODE).lower()
    if mode == "off":
        return {"status": "skipped", "allowed": True}
    from . import metadata_check
    r = metadata_check.check_images(before, after)       # satellite metadata in both files -> skip the VLM
    if r:
        return {"status": "passed", "allowed": True, **r}
    try:
        r = vlm.check_images(before, after)
        r["checked_by"] = vlm.model_name()
    except vlm.VLMError as e:
        return {"status": "unavailable", "allowed": mode != "strict", "error": str(e)[:300]}
    return {"status": "passed" if r["usable_for_analysis"] else "rejected",
            "allowed": r["usable_for_analysis"], **r}


def get_scene(before, after, scene_id, use_cache=True):
    return scene_mod.analyse(before, after, scene_id, use_cache)


def official(result, qid):
    """Exactly the three fields of the submission format."""
    a = result["answer"]
    return {"id": qid, "answer": a if isinstance(a, int) else str(a).lower(), "region": result["region"]}


def ask(scene, question, qid, use_vlm=True):
    query, source = query_parser.parse(question, use_vlm)
    res = reasoning.answer(query, scene)
    return {**official(res, qid),
            "region_name": res["region_name"],
            "question": question,
            "question_type": query["question_type"],
            "damage_levels": query["damage_levels"],
            "parser": source,
            "query": query,
            "evidence_building_ids": res["evidence_building_ids"],
            "note": res["note"],
            "scene_id": scene["scene_id"]}


def answer_question(scene_id, question, qid, use_vlm=True):
    """Tool-calling flow used by the web app:
    question -> VLM parse (names the tool) -> run that tool on the pair -> deterministic answer."""
    query, source = query_parser.parse(question, use_vlm)
    scene, ran_now, secs = None, False, 0.0
    if query["tool"]:
        t0 = time.time()
        scene, ran_now = tools.call_tool(query, scene_id)
        secs = round(time.time() - t0, 2)
        res = reasoning.answer(query, scene)
    else:
        res = reasoning.answer(query, {"image_width": 0, "image_height": 0, "buildings": []})
    return {**official(res, qid),
            "region_name": res["region_name"],
            "question": question,
            "question_type": query["question_type"],
            "damage_levels": query["damage_levels"],
            "parser": source,
            "query": query,
            "tool": query["tool"],
            "tool_ran_now": ran_now,
            "tool_seconds": secs,
            "evidence_building_ids": res["evidence_building_ids"],
            "note": res["note"],
            "scene_id": scene_id,
            **summarize(question, query, res, use_vlm)}, scene


LEVEL_WORDS = {"no_damage": "undamaged", "minor": "minor-damage", "major": "major-damage", "destroyed": "destroyed"}


def _template_summary(query, res):
    """Plain-code summary, used when the VLM is off or fails."""
    a, t = res["answer"], query["question_type"]
    if a == config.CBD:
        return "This cannot be determined from the images" + (f": {res['note']}." if res.get("note") else ".")
    lv = query["damage_levels"]
    what = "buildings" if len(lv) == 4 else (
        "damaged buildings" if lv == ["minor", "major", "destroyed"] else
        " or ".join(LEVEL_WORDS[x] for x in lv) + " buildings")
    if t == "count":
        where = f"the {query['region']} quadrant" if query.get("region") else "the image"
        return f"There {'is' if a == 1 else 'are'} {a} {what if a != 1 else what[:-1]} in {where}."
    if t == "most_damaged_quadrant":
        return f"The {a} quadrant has the most {what}."
    if t == "compare_halves":
        x, y = query["comparison_regions"]
        return (f"Yes, the {x} half has more {what} than the {y} half." if a == "yes" else
                f"No, the {x} half does not have more {what} than the {y} half.") + (f" ({res['note']})" if res.get("note") else "")
    return str(a)


def summarize(question, query, res, use_vlm=True):
    """Answer -> 1-2 sentence summary. Qwen3.5-2B writes it from the computed facts only;
    if the VLM is unavailable, a fixed template is used."""
    facts = {"question": question, "answer": res["answer"], "question_type": query["question_type"],
             "damage_levels": query["damage_levels"], "region": res["region_name"] or query.get("region"),
             "evidence_buildings": len(res["evidence_building_ids"]), "note": res["note"]}
    if use_vlm:
        try:
            text = vlm.summarize_raw(facts).get("summary")
            if isinstance(text, str) and text.strip():
                return {"summary": text.strip(), "summary_by": "vlm"}
        except vlm.VLMError:
            pass
    return {"summary": _template_summary(query, res), "summary_by": "template"}
