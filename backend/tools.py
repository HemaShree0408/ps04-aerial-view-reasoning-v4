"""Tool calling: the parsed question names the tool, this module runs it.

The input is the VLM's (or template rules') parsed query, e.g.
    {"question_type": "count", "damage_levels": [...], "region": "top-left", "tool": "segment"}

Two tools:
    segment               Mask2Former on the BEFORE image -> buildings (no damage grading)
                          used when the question only counts buildings (no damage / severity words)
    segment_and_classify  segment, then the Siamese U-Net grades every building's damage
                          used when damage / severity is mentioned, and for quadrant / half comparisons

Results are cached per image pair, so a tool never runs twice on the same pair, and
segment_and_classify reuses an earlier segment result.
"""
import time

import cv2
import numpy as np
from PIL import Image

from . import config, damage, scene as scene_mod, segmentation


def _images(scene_id):
    """The uploaded before / after files of a pair."""
    def find(when):
        hits = sorted(config.UPLOADS.glob(f"{scene_id}_{when}.*"))
        if not hits:
            raise FileNotFoundError(f"no {when} image uploaded for {scene_id}")
        return hits[0]
    pre = Image.open(find("pre")).convert("RGB")
    post = Image.open(find("post")).convert("RGB")
    if post.size != pre.size:
        post = post.resize(pre.size, Image.BILINEAR)
    return pre, post


def stage_of(scene):
    """'segmented' or 'classified' (scenes cached before tool calling were always classified)."""
    return scene.get("stage", "classified") if scene else None


def segment(scene_id):
    """Tool 1: find buildings. Returns the scene with polygons, centroids and quadrants, damage = None."""
    s = scene_mod.load_scene(scene_id)
    if s:
        return s
    pre, _ = _images(scene_id)
    t0 = time.time()
    _, _, recs = segmentation.detect(pre)
    for r in recs:
        r["damage"], r["damage_confidence"] = None, None
    s = scene_mod.finalize(scene_id, recs, pre.size[0], pre.size[1], "models",
                           {"segmentation": round(time.time() - t0, 2)},
                           {"stage": "segmented",
                            "models": {"segmentation": "Mask2Former (teammate-trained)"}})
    return scene_mod.save_scene(s)


def segment_and_classify(scene_id):
    """Tool 2: find buildings (reusing tool 1 if it already ran), then grade each one's damage."""
    s = segment(scene_id)
    if stage_of(s) == "classified":
        return s
    pre, post = _images(scene_id)
    w, h = pre.size
    lab = np.zeros((h, w), np.int32)                      # building i painted with label i
    for i, b in enumerate(s["buildings"], 1):
        cv2.fillPoly(lab, [np.round(np.array(b["polygon"])).astype(np.int32)], i)
    t0 = time.time()
    z = damage.score_map(np.asarray(pre), np.asarray(post))
    for b, (level, conf) in zip(s["buildings"], damage.grade_instances(z, lab, len(s["buildings"]))):
        b["damage"], b["damage_confidence"] = level, conf
    timings = {**s.get("timings_s", {}), "damage": round(time.time() - t0, 2)}
    s = scene_mod.finalize(scene_id, s["buildings"], w, h, "models", timings,
                           {"stage": "classified",
                            "models": {"segmentation": "Mask2Former (teammate-trained)", "damage": config.UNET_PATH.name}})
    return scene_mod.save_scene(s)


TOOLS = {"segment": segment, "segment_and_classify": segment_and_classify}


def call_tool(query, scene_id):
    """Run the tool named in the parsed query -> (scene, ran_now)."""
    name = query.get("tool")
    if name not in TOOLS:
        raise ValueError(f"unknown tool {name!r}")
    before = stage_of(scene_mod.load_scene(scene_id))
    s = TOOLS[name](scene_id)
    ran_now = before is None or (name == "segment_and_classify" and before == "segmented")
    return s, ran_now
