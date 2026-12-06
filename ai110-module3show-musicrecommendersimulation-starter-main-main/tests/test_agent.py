"""Tests for the agentic layer. These test DECISIONS (act / ask / refuse), not just outputs."""
import json
import random
from pathlib import Path

import pytest

from src import agent as agent_module
from src.agent import (AUTO_THRESHOLD, MIN_QUEUE, QUEUE_SIM_FLOOR, QUEUE_TASTE_FLOOR, Action,
                       PlaylistAgent)
from src.agent_eval import evaluate_all
from src.recommender import load_songs
from src.scoring import MOOD_VALENCE

CSV = str(Path(__file__).resolve().parents[1] / "data" / "songs.csv")
SONGS = load_songs(CSV)

GOOD = {"favorite_genre": "lofi", "favorite_mood": "chill", "target_energy": 0.35, "likes_acoustic": True}
METAL = {"favorite_genre": "metal", "favorite_mood": "triumphant", "target_energy": 0.95, "likes_acoustic": False}


@pytest.fixture
def agent():
    return PlaylistAgent(SONGS)


# ---- the three actions ---------------------------------------------------------------------
def test_confident_profile_auto_queues(agent):
    d = agent.run(GOOD)
    assert d.action is Action.AUTO_QUEUE
    assert d.confidence >= AUTO_THRESHOLD
    assert len(d.queue) >= MIN_QUEUE and d.recommendations


def test_thin_catalog_proposes_and_does_not_queue(agent):
    d = agent.run(METAL)
    assert d.action is Action.PROPOSE
    assert d.queue == [] and d.recommendations
    assert any("autoplay" in q.lower() for q in d.questions)


def test_unsatisfiable_profile_defers_with_no_recommendations(agent):
    d = agent.run({"favorite_genre": "country", "favorite_mood": "sad", "target_energy": 0.9,
                   "target_valence": 0.1, "likes_acoustic": True})
    assert d.action is Action.DEFER
    assert d.recommendations == [] and d.queue == []
    assert d.questions


# ---- input validation (fail safely, never crash) -----------------------------------------------
@pytest.mark.parametrize("bad", [
    None, 5, "pop", [], {},
    {**GOOD, "target_energy": 1.7},
    {**GOOD, "target_energy": -0.1},
    {**GOOD, "target_energy": "high"},
    {**GOOD, "target_energy": float("nan")},
    {**GOOD, "target_energy": float("inf")},
    {**GOOD, "target_energy": True},          # bool is not a number here
    {**GOOD, "likes_acoustic": "yes"},
    {**GOOD, "favorite_genre": ""},
    {**GOOD, "favorite_genre": ["pop"]},
    {**GOOD, "favorite_genre": "x" * 500},
    {**GOOD, "target_tempo_bpm": 9999},
    {**GOOD, "target_valence": 3},
])
def test_invalid_input_defers_without_crashing(agent, bad):
    d = agent.run(bad)
    assert d.action is Action.DEFER
    assert d.confidence == 0.0 and d.recommendations == [] and d.queue == []


def test_missing_field_is_named_in_the_question(agent):
    d = agent.run({k: v for k, v in GOOD.items() if k != "target_energy"})
    assert any("target_energy" in q for q in d.questions)


# ---- warnings and repairs lower autonomy ------------------------------------------------------
def test_unknown_genre_is_repaired_but_capped_at_propose(agent):
    d = agent.run({**GOOD, "favorite_genre": "polka", "favorite_mood": "happy",
                   "target_energy": 0.8, "likes_acoustic": False})
    assert d.repairs, "the agent must disclose that it changed the profile"
    assert d.action is Action.PROPOSE
    assert any("I changed something" in q for q in d.questions)


def test_contradictions_are_flagged(agent):
    codes = {i.code for i in agent.analyze({**METAL, "likes_acoustic": True})}
    assert "energy_vs_acoustic" in codes
    codes = {i.code for i in agent.analyze({**METAL, "target_tempo_bpm": 50})}
    assert "tempo_vs_energy" in codes


def test_double_time_tempo_is_not_a_contradiction(agent):
    # 70 BPM at energy 0.8 looks odd, but it is half of 140, which fits. No warning.
    codes = {i.code for i in agent.analyze({**METAL, "target_energy": 0.8, "target_tempo_bpm": 70})}
    assert "tempo_vs_energy" not in codes


def test_any_warning_blocks_auto_queue(agent):
    d = agent.run({**GOOD, "favorite_mood": "melancholy"})
    assert d.issues and d.action is not Action.AUTO_QUEUE


# ---- reflection: queue floors and fragile picks ---------------------------------------------------
def test_queue_never_contains_weak_or_off_flow_songs(agent):
    for profile in (GOOD, {"favorite_genre": "pop", "favorite_mood": "happy", "target_energy": 0.8,
                           "target_tempo_bpm": 124, "target_valence": 0.82, "likes_acoustic": False}):
        d = agent.run(profile, seed_title="Gym Hero")
        for q in d.queue:
            assert q["taste"] >= QUEUE_TASTE_FLOOR and q["similarity"] >= QUEUE_SIM_FLOOR


def test_weak_queue_tail_is_cut_and_logged(agent):
    # The raw algorithm ends this walk on 'Iron Cathedral' (taste 0.58, similarity 0.48).
    d = agent.run({"favorite_genre": "pop", "favorite_mood": "happy", "target_energy": 0.80,
                   "target_tempo_bpm": 124, "target_valence": 0.82, "likes_acoustic": False},
                  seed_title="Gym Hero")
    assert "Iron Cathedral" not in [q["title"] for q in d.queue]
    assert any("cut 'Iron Cathedral'" in line for line in d.trace)


def test_short_queue_downgrades_auto_to_propose(agent, monkeypatch):
    monkeypatch.setattr(agent_module, "QUEUE_TASTE_FLOOR", 0.999)   # nothing can survive
    d = agent.run(GOOD)
    assert d.action is Action.PROPOSE and d.queue == []
    assert any("downgrade" in line for line in d.trace)


def test_fragile_top_pick_downgrades_auto_to_propose(agent, monkeypatch):
    monkeypatch.setattr(agent_module, "STABILITY_FLOOR", 1.01)      # no pick can be stable enough
    d = agent.run(GOOD)
    assert d.action is Action.PROPOSE
    assert any("fragile" in line for line in d.trace)


def test_stability_is_a_fraction(agent):
    d = agent.run(GOOD)
    assert 0.0 <= d.metrics["stability"] <= 1.0


# ---- human in the loop ----------------------------------------------------------------------
def test_confirm_builds_queue_for_propose_only(agent):
    d = agent.run(METAL)
    assert d.action is Action.PROPOSE
    agent.confirm(d)
    assert "human: confirmed" in d.trace
    for q in d.queue:
        assert q["taste"] >= QUEUE_TASTE_FLOOR


def test_confirm_refuses_defer_and_auto(agent):
    with pytest.raises(ValueError):
        agent.confirm(agent.run({}))
    with pytest.raises(ValueError):
        agent.confirm(agent.run(GOOD))


# ---- determinism, audit log, and invariants over many profiles -----------------------------------
def test_agent_is_deterministic(agent):
    assert agent.run(GOOD).to_dict() == agent.run(GOOD).to_dict()


def test_audit_log_records_every_decision(tmp_path):
    log = tmp_path / "logs" / "d.jsonl"
    a = PlaylistAgent(SONGS, log_path=str(log))
    a.run(GOOD)
    a.run({})
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["action"] for r in lines] == ["AUTO_QUEUE", "DEFER"]
    assert lines[1]["profile"] == {}


def test_invariants_hold_on_random_profiles(agent):
    rng = random.Random(1)
    genres = agent.genres + ["polka", "country"]
    for _ in range(300):
        p = {"favorite_genre": rng.choice(genres), "favorite_mood": rng.choice(list(MOOD_VALENCE)),
             "target_energy": round(rng.random(), 2), "likes_acoustic": rng.random() < 0.5}
        d = agent.run(p)
        if d.action is Action.AUTO_QUEUE:
            assert not d.issues and not d.repairs and d.confidence >= AUTO_THRESHOLD
            assert len(d.queue) >= MIN_QUEUE
        if d.action is Action.DEFER:
            assert d.recommendations == [] and d.queue == []
        if d.action is Action.PROPOSE:
            assert d.queue == []


def test_decision_scenarios_all_correct_and_none_unsafe(agent):
    result = evaluate_all(agent)
    assert result["passed"] == result["total"]
    assert result["unsafe_acts"] == 0
