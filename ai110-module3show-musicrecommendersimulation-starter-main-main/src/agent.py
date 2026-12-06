"""
TuneGuard: an agentic layer on top of the music recommender (see AGENT.md).

The recommender (scoring.py / ranking.py) is the "model". This module wraps it in a workflow
that decides *whether it should act*, not just what to recommend:

    ANALYZE  -> validate the profile, look for contradictions, check catalog coverage
    PLAN     -> score the catalog, compute a confidence for the result
    ACT      -> AUTO_QUEUE (start an autoplay queue), PROPOSE (show picks, ask first), or DEFER (ask questions)
    REFLECT  -> critique the proposed action: stability, weak queue tail; downgrade if it doesn't hold up

Everything is deterministic, so every decision can be unit-tested and replayed from the audit log.
"""
import json
import math
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from src.ranking import build_playlist, rank
from src.scoring import MOOD_VALENCE, genre_match, route


class Action(str, Enum):
    AUTO_QUEUE = "AUTO_QUEUE"   # confident: recommend AND start the autoplay queue
    PROPOSE = "PROPOSE"         # medium: show picks, wait for a human to confirm before queueing
    DEFER = "DEFER"             # low / invalid: make no recommendation, ask the human questions


# ---- Guardrail constants (every one is a named, testable knob) -------------------------------
AUTO_THRESHOLD = 0.75       # confidence needed to act without asking
DEFER_THRESHOLD = 0.50      # below this the agent refuses to recommend
WARNING_PENALTY = 0.08      # confidence lost per warning
GOOD_SCORE = 0.60           # a song "fits" if its taste score is at least this
QUEUE_TASTE_FLOOR = 0.60    # queue songs below this taste score are cut
QUEUE_SIM_FLOOR = 0.50      # queue songs less similar than this to the previous song are cut
MIN_QUEUE = 3               # a queue shorter than this is not worth auto-starting
STABILITY_FLOOR = 0.50      # share of small profile nudges that must keep the same #1 pick
MAX_TEXT = 40               # longest accepted genre/mood string

REQUIRED = ("favorite_genre", "favorite_mood", "target_energy", "likes_acoustic")


@dataclass
class Issue:
    level: str       # "error" (cannot act) or "warning" (lowers confidence)
    code: str
    message: str


@dataclass
class Decision:
    action: Action
    confidence: float
    profile: Dict
    recommendations: List[Dict] = field(default_factory=list)
    queue: List[Dict] = field(default_factory=list)
    issues: List[Issue] = field(default_factory=list)
    questions: List[str] = field(default_factory=list)
    repairs: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    trace: List[str] = field(default_factory=list)   # the agent's reasoning, step by step

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["action"] = self.action.value
        return d


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


class PlaylistAgent:
    def __init__(self, songs: List[Dict], log_path: Optional[str] = None):
        self.songs = songs
        self.log_path = Path(log_path) if log_path else None
        self.genres = sorted({s["genre"] for s in songs})
        self.moods = sorted({s["mood"] for s in songs})

    # ------------------------------------------------------------------ public API
    def run(self, profile: Dict, seed_title: Optional[str] = None, k: int = 5) -> Decision:
        trace: List[str] = []

        # 1. ANALYZE ---------------------------------------------------------------
        issues = self.analyze(profile)
        errors = [i for i in issues if i.level == "error"]
        for i in issues:
            trace.append(f"analyze: {i.level} [{i.code}] {i.message}")
        if errors:
            trace.append("analyze: profile is invalid, refusing to score it")
            return self._finish(Decision(
                Action.DEFER, 0.0, dict(profile) if isinstance(profile, dict) else {},
                issues=issues, trace=trace,
                questions=[i.message for i in errors] + ["Please fix the fields above and try again."],
            ))

        profile = dict(profile)
        repairs: List[str] = []

        # 2. PLAN: score the catalog, then evaluate how much we should trust the result
        ranked = rank(profile, self.songs)
        metrics = self.evaluate(ranked, k, issues)
        trace.append(self._metrics_line(metrics))

        # Reflection step 1: one repair attempt for an unknown genre. Because the user's genre
        # matched nothing, every song lost its genre points and confidence is deflated for the
        # wrong reason. Re-score with the genre of the best non-genre match and say so.
        if any(i.code == "unknown_genre" for i in issues):
            guess = ranked[0][0]["genre"]
            repairs.append(f"genre '{profile['favorite_genre']}' is not in the catalog; "
                           f"assumed '{guess}' (the closest overall match)")
            profile["favorite_genre"] = guess
            ranked = rank(profile, self.songs)
            metrics = self.evaluate(ranked, k, issues)   # warning penalty stays
            trace.append(f"reflect: repaired genre -> '{guess}'. {self._metrics_line(metrics)}")

        confidence = metrics["confidence"]

        # 3. ACT: map confidence to an action ------------------------------------------
        if confidence < DEFER_THRESHOLD:
            action = Action.DEFER
            trace.append(f"act: confidence {confidence:.2f} < {DEFER_THRESHOLD} -> DEFER")
        elif confidence >= AUTO_THRESHOLD and not issues and not repairs:
            action = Action.AUTO_QUEUE
            trace.append(f"act: confidence {confidence:.2f} >= {AUTO_THRESHOLD}, no issues -> AUTO_QUEUE")
        else:
            action = Action.PROPOSE
            why = "warnings/repairs present" if (issues or repairs) else f"confidence {confidence:.2f} < {AUTO_THRESHOLD}"
            trace.append(f"act: {why} -> PROPOSE (needs human confirmation)")

        # 4. REFLECT: critique the action before committing to it ------------------------
        stability = self.stability(profile, ranked[0][0]["id"])
        metrics["stability"] = stability
        trace.append(f"reflect: top pick stays #1 under {stability:.0%} of small profile nudges")
        if action is Action.AUTO_QUEUE and stability < STABILITY_FLOOR:
            action = Action.PROPOSE
            trace.append("reflect: top pick is fragile -> downgrade AUTO_QUEUE to PROPOSE")

        recs = self._describe(ranked[:k])
        decision = Decision(action, confidence, profile, recommendations=recs, issues=issues,
                            repairs=repairs, metrics=metrics, trace=trace)

        if action is Action.AUTO_QUEUE:
            queue = self._queue(profile, seed_title, ranked, k, trace)
            if len(queue) < MIN_QUEUE:
                decision.action = Action.PROPOSE
                trace.append(f"reflect: only {len(queue)} songs survived the queue floors -> downgrade to PROPOSE")
            else:
                decision.queue = queue
        elif action is Action.PROPOSE:
            decision.questions = ["Start an autoplay queue from these picks? (call agent.confirm(decision))"]
            for r in repairs:
                decision.questions.insert(0, f"I changed something: {r}. Is that okay?")
            for i in issues:
                if i.level == "warning":
                    decision.questions.insert(0, f"Check your profile: {i.message}")
        else:  # DEFER for low confidence
            decision.recommendations = []   # refusing to recommend is the point
            decision.questions = self._clarifying_questions(profile, ranked, issues)

        return self._finish(decision)

    def confirm(self, decision: Decision, seed_title: Optional[str] = None, k: int = 5) -> Decision:
        """The human said yes to a PROPOSE decision: build the queue now (floors still apply)."""
        if decision.action is not Action.PROPOSE:
            raise ValueError(f"only PROPOSE decisions can be confirmed (this one is {decision.action.value})")
        ranked = rank(decision.profile, self.songs)
        decision.trace.append("human: confirmed")
        decision.queue = self._queue(decision.profile, seed_title, ranked, k, decision.trace)
        decision.questions = []
        self._finish(decision)
        return decision

    # ------------------------------------------------------------------ ANALYZE
    def analyze(self, profile) -> List[Issue]:
        if not isinstance(profile, dict):
            return [Issue("error", "bad_profile", "Profile must be a dict of preferences.")]
        issues: List[Issue] = []
        for key in REQUIRED:
            if key not in profile or profile[key] is None:
                issues.append(Issue("error", "missing_field", f"'{key}' is required."))
        if issues:
            return issues

        for key in ("favorite_genre", "favorite_mood"):
            v = profile[key]
            if not isinstance(v, str) or not v.strip():
                issues.append(Issue("error", "bad_text", f"'{key}' must be a non-empty string."))
            elif len(v) > MAX_TEXT:
                issues.append(Issue("error", "bad_text", f"'{key}' is longer than {MAX_TEXT} characters."))
        if not isinstance(profile["likes_acoustic"], bool):
            issues.append(Issue("error", "bad_type", "'likes_acoustic' must be true or false."))
        for key, lo, hi in (("target_energy", 0.0, 1.0), ("target_valence", 0.0, 1.0),
                            ("target_tempo_bpm", 40, 220)):
            v = profile.get(key)
            if v is None and key != "target_energy":
                continue
            if not _is_number(v):
                issues.append(Issue("error", "bad_type", f"'{key}' must be a finite number."))
            elif not lo <= v <= hi:
                issues.append(Issue("error", "out_of_range", f"'{key}' = {v} is outside {lo}..{hi}."))
        if issues:
            return issues

        genre, mood = profile["favorite_genre"].strip().lower(), profile["favorite_mood"].strip().lower()
        energy = profile["target_energy"]

        if not any(genre_match(genre, g) > 0 for g in self.genres):
            issues.append(Issue("warning", "unknown_genre",
                                f"No song in the catalog is in or near '{genre}'."))
        if mood not in MOOD_VALENCE and mood not in self.moods:
            issues.append(Issue("warning", "unknown_mood", f"The mood '{mood}' is not one the system knows."))
        if energy >= 0.65 and profile["likes_acoustic"]:
            issues.append(Issue("warning", "energy_vs_acoustic",
                                "High energy and a preference for acoustic sound rarely go together "
                                "in this catalog; the acoustic preference will count for little."))
        if profile.get("target_tempo_bpm") is not None:
            expected = 60 + 100 * energy
            if abs(profile["target_tempo_bpm"] - expected) > 50 and not any(
                    abs(profile["target_tempo_bpm"] * m - expected) <= 25 for m in (0.5, 2)):
                issues.append(Issue("warning", "tempo_vs_energy",
                                    f"A tempo of {profile['target_tempo_bpm']} BPM is far from what "
                                    f"energy {energy} usually implies (~{expected:.0f} BPM)."))
        if profile.get("target_valence") is not None and mood in MOOD_VALENCE:
            if abs(profile["target_valence"] - MOOD_VALENCE[mood]) > 0.45:
                issues.append(Issue("warning", "valence_vs_mood",
                                    f"Target brightness {profile['target_valence']} does not fit the "
                                    f"mood '{mood}' (usually ~{MOOD_VALENCE[mood]})."))
        return issues

    # ------------------------------------------------------------------ EVALUATE
    def evaluate(self, ranked, k: int, issues: List[Issue]) -> Dict[str, float]:
        """
        confidence = 0.7 * quality + 0.3 * depth - 0.08 * warnings
          quality = mean taste score of the top-k  (how good are the picks we would hand over?)
          depth   = share of k slots filled by songs scoring >= GOOD_SCORE (is there enough good choice?)
        """
        scores = [s for _, s, _ in ranked]
        top = scores[:k]
        quality = sum(top) / len(top)
        depth = min(1.0, sum(s >= GOOD_SCORE for s in scores) / k)
        warnings = sum(i.level == "warning" for i in issues)
        confidence = max(0.0, min(1.0, 0.7 * quality + 0.3 * depth - WARNING_PENALTY * warnings))
        return {"quality": round(quality, 3), "depth": round(depth, 3),
                "top_score": round(scores[0], 3), "warnings": warnings,
                "confidence": round(confidence, 3)}

    def stability(self, profile: Dict, top_id: int) -> float:
        """Share of small profile nudges (energy +-0.05, valence/tempo +-) that keep the same #1."""
        from src.scoring import resolve_targets
        tempo, valence = resolve_targets(profile)
        nudges = [
            {"target_energy": min(1.0, profile["target_energy"] + 0.05)},
            {"target_energy": max(0.0, profile["target_energy"] - 0.05)},
            {"target_tempo_bpm": tempo + 8},
            {"target_tempo_bpm": tempo - 8},
            {"target_valence": min(1.0, valence + 0.08)},
            {"target_valence": max(0.0, valence - 0.08)},
        ]
        same = 0
        for n in nudges:
            variant = {**profile, **n}
            # keep derived targets pinned so only the nudged field moves
            variant.setdefault("target_tempo_bpm", tempo)
            variant.setdefault("target_valence", valence)
            if rank(variant, self.songs)[0][0]["id"] == top_id:
                same += 1
        return same / len(nudges)

    # ------------------------------------------------------------------ ACT helpers
    def _queue(self, profile, seed_title, ranked, k, trace) -> List[Dict]:
        seed = next((s for s in self.songs if s["title"] == seed_title), None) if seed_title else None
        if seed is None:
            seed = ranked[0][0]
            trace.append(f"act: no seed given, seeding the queue with the top pick '{seed['title']}'")
        walk = build_playlist(profile, self.songs, seed, k)
        kept = []
        for song, sim, taste in walk:
            if taste < QUEUE_TASTE_FLOOR or sim < QUEUE_SIM_FLOOR:
                trace.append(f"reflect: cut '{song['title']}' and everything after it "
                             f"(taste {taste:.2f}, similarity {sim:.2f}); a short queue beats a weak one")
                break
            kept.append({"title": song["title"], "artist": song["artist"], "genre": song["genre"],
                         "similarity": round(sim, 2), "taste": round(taste, 2)})
        return kept

    def _describe(self, ranked_slice) -> List[Dict]:
        return [{"title": s["title"], "artist": s["artist"], "genre": s["genre"],
                 "score": round(score, 2), "why": "; ".join(reasons)}
                for s, score, reasons in ranked_slice]

    def _clarifying_questions(self, profile, ranked, issues) -> List[str]:
        best = ranked[0]
        qs = [f"Nothing in the catalog fits this profile well (best match: '{best[0]['title']}' "
              f"at {best[1]:.2f}). I'd rather ask than guess."]
        for i in issues:
            if i.level == "warning":
                qs.append(f"Did you mean something different? {i.message}")
        qs.append(f"Which of these genres is closest to what you want: {', '.join(self.genres)}?")
        qs.append("Would you relax the energy target, or pick a different mood?")
        return qs

    @staticmethod
    def _metrics_line(m: Dict) -> str:
        return (f"evaluate: quality {m['quality']:.2f}, depth {m['depth']:.2f}, "
                f"warnings {m['warnings']} -> confidence {m['confidence']:.2f}")

    # ------------------------------------------------------------------ audit log
    def _finish(self, decision: Decision) -> Decision:
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "action": decision.action.value,
                      "confidence": decision.confidence, "profile": decision.profile,
                      "issues": [i.code for i in decision.issues],
                      "picks": [r["title"] for r in decision.recommendations],
                      "queue": [q["title"] for q in decision.queue], "repairs": decision.repairs}
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        return decision
