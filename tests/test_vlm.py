import json

import numpy as np
import pytest

from aerialtrack.events import Event, EventEngine
from aerialtrack.vlm import (
    CATEGORIES, PROMPTS, Case, EventCascade, MockVLM, benchmark, benchmark_all, build_prompt, cascade_cost_report,
    load_cases, make_synthetic_cases, parse_response, periodic_call_count,
)


def test_prompts_build_and_embed_the_event():
    for v in PROMPTS:
        assert "{event}" not in build_prompt(v, "loitering")
    assert "loitering" in build_prompt("json_context", "loitering")
    assert all(c in build_prompt("json") for c in CATEGORIES)
    with pytest.raises(ValueError):
        build_prompt("nope")


GOOD = '{"hazard": true, "category": "loitering", "severity": 2, "reason": "x"}'


def test_parse_clean_json():
    p = parse_response(GOOD)
    assert p.ok and not p.repaired and p.hazard is True and p.category == "loitering" and p.severity == 2


def test_parse_json_inside_prose_and_fences():
    assert parse_response("Sure! Here you go:\n```json\n" + GOOD + "\n```\nHope it helps.").ok
    assert parse_response("Answer: " + GOOD + " Thanks").hazard is True


def test_parse_repairs_common_defects():
    for bad in (GOOD[:-1] + ",}", GOOD[:-10], GOOD.replace("true", "True"), "{'hazard': false, 'category': 'none'}"):
        p = parse_response(bad)
        assert p.ok and p.repaired, bad
    assert parse_response("{'hazard': false, 'category': 'none'}").hazard is False


def test_parse_normalises_odd_values():
    p = parse_response('{"hazard": "yes", "category": "Person In Restricted Zone", "severity": "7"}')
    assert p.hazard is True and p.category == "person_in_restricted_zone" and p.severity == 3
    p = parse_response('{"hazard": true, "category": "alien invasion", "severity": "high"}')
    assert p.category == "other" and p.severity == 0
    p = parse_response('{"hazard": false, "category": "loitering"}')
    assert p.category == "none"                  # a non hazard cannot carry a category


def test_parse_free_text_is_flagged_not_ok():
    pos = parse_response("I can see a suspicious person near the door.")
    neg = parse_response("There is nothing suspicious here.")
    assert not pos.ok and pos.hazard is True and not neg.ok and neg.hazard is False
    assert not parse_response("").ok and parse_response("").hazard is False


def test_benchmark_perfect_and_always_wrong_models():
    cases = make_synthetic_cases(80, seed=1)
    perfect = benchmark(MockVLM(skill=1.0, fp_rate=0.0), cases, "json")
    assert perfect["accuracy"] == perfect["f1"] == perfect["category_accuracy"] == 1.0 and perfect["false_alarm_rate"] == 0.0
    worst = benchmark(MockVLM(skill=0.0, fp_rate=1.0), cases, "json")
    assert worst["recall"] == 0.0 and worst["false_alarm_rate"] == 1.0 and worst["accuracy"] == 0.0


def test_benchmark_counts_format_failures_and_repairs():
    cases = make_synthetic_cases(40, seed=2)
    assert benchmark(MockVLM(style="prose"), cases)["format_failure_rate"] == 1.0
    r = benchmark(MockVLM(style="fenced_trailing_comma"), cases)
    assert r["format_failure_rate"] == 0.0 and r["repaired_rate"] == 1.0
    # the keyword fallback still scores the prose verdicts, so failures are not hidden as silence
    assert benchmark(MockVLM(style="prose", skill=1.0, fp_rate=0.0), cases)["recall"] == 1.0


def test_benchmark_all_runs_every_variant_and_measures_latency():
    cases = make_synthetic_cases(10, seed=3)
    rows = benchmark_all(lambda: MockVLM(latency_s=0.002), cases)
    assert [r["variant"] for r in rows] == list(PROMPTS) and all(r["latency_mean_s"] >= 0.002 for r in rows)


def test_load_cases_reads_jsonl(tmp_path):
    import cv2

    cv2.imwrite(str(tmp_path / "a.jpg"), np.zeros((8, 8, 3), np.uint8))
    (tmp_path / "c.jsonl").write_text(json.dumps({"image": "a.jpg", "hazard": True, "category": "loitering"}) + "\n\n")
    cs = load_cases(str(tmp_path / "c.jsonl"), str(tmp_path))
    assert len(cs) == 1 and cs[0].hazard and cs[0].image.shape == (8, 8, 3)
    (tmp_path / "d.jsonl").write_text(json.dumps({"image": "missing.jpg", "hazard": False}) + "\n")
    with pytest.raises(FileNotFoundError):
        load_cases(str(tmp_path / "d.jsonl"), str(tmp_path))


def test_cascade_calls_only_on_listed_events_with_cooldown():
    vlm = MockVLM(skill=1.0)
    cas = EventCascade(vlm, cooldown_frames=100)
    frame = np.zeros((10, 10, 3), np.uint8)
    assert cas.on_events(0, frame, [Event(0, "new_identity", 1)]) == []
    r = cas.on_events(5, frame, [Event(5, "zone_entry", 1, "yard")])
    assert len(r) == 1 and vlm.calls == 1
    assert cas.on_events(50, frame, [Event(50, "zone_entry", 1, "yard")]) == []        # cooldown
    assert len(cas.on_events(200, frame, [Event(200, "zone_entry", 1, "yard")])) == 1  # expired
    assert len(cas.on_events(60, frame, [Event(60, "zone_entry", 2, "yard")])) == 1    # other identity
    assert cas.calls == 3


def test_cascade_with_the_event_engine_cuts_calls_massively():
    zone = {"yard": np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)}
    eng = EventEngine(zone, fps=10, loiter_s=3)
    cas = EventCascade(MockVLM(), cooldown_frames=10_000)
    frame = np.zeros((120, 120, 3), np.uint8)
    n = 3000
    for f in range(n):
        rows = [(1, 40, 20, 50, 60, 0)] if f >= 100 else []          # one person walks in and stays
        cas.on_events(f, frame, eng.update(f, rows))
    assert cas.calls == 2                                               # zone entry and loitering, nothing else
    rep = cascade_cost_report(n, fps=10, cascade_calls=cas.calls)
    assert rep["periodic_calls"] == 300 and rep["call_reduction_factor"] == 150.0
    assert periodic_call_count(100, 0) == 100
    assert cascade_cost_report(10, 10, 0)["call_reduction_factor"] == float("inf")
