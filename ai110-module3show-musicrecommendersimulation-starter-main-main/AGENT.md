# TuneGuard: An Agentic Layer for the Music Recommender

**Module 5 project: Applied AI System.** The base system is my music recommender (`ALGORITHM.md`).
TuneGuard wraps it in a workflow that decides *whether it should act* before it acts.

> A recommender that always returns five songs is a function. An agent has three options:
> **act**, **ask**, or **refuse**, and it has to be able to say why.

---

## 1. The problem

The recommender scores every song and always returns a top-k, even when the profile makes no sense
(`metal + sad + acoustic + 50 BPM`) or the catalog has nothing close. Its autoplay walk will also pad a
queue with songs that don't belong: for my own taste profile it ends on *Iron Cathedral* (metal) at
taste 0.58 and similarity 0.48. Starting an autoplay queue is the "action" in this system. Nobody confirms it,
and it replaces what the listener hears next, so it should only happen when the system is confident.

## 2. The workflow

```
 profile ──► ANALYZE ──► PLAN/EVALUATE ──► ACT ──► REFLECT ──► decision + trace + audit log
              │              │               │         │
   validate, find       score catalog,    pick one of   critique the action:
   contradictions,      compute           3 actions     • is the #1 pick stable?
   check coverage       confidence                      • is the queue tail weak?
              │                               │         • can it be repaired? (disclosed)
        errors ► DEFER                        │         downgrade if it fails
                                              ▼
              AUTO_QUEUE  confidence ≥ 0.75, no warnings, no repairs  → recommend AND start queue
              PROPOSE     0.50 ≤ confidence < 0.75, or any warning    → show picks, ask a human first
              DEFER       confidence < 0.50, or invalid input         → no picks, ask clarifying questions
```

| Stage | What it does | Code |
|---|---|---|
| **Analyze** | Type/range checks (errors) and contradiction/coverage checks (warnings) | `PlaylistAgent.analyze` |
| **Plan / Evaluate** | Runs the recommender's `rank`, then computes confidence | `PlaylistAgent.evaluate` |
| **Act** | Maps confidence + issues to `AUTO_QUEUE` / `PROPOSE` / `DEFER` | `PlaylistAgent.run` |
| **Reflect** | Stability check, weak-tail cut, short-queue downgrade, one disclosed repair | `stability`, `_queue`, `run` |
| **Human in the loop** | `PROPOSE` waits for `agent.confirm(decision)` | `PlaylistAgent.confirm` |
| **Audit** | One JSON line per decision: profile, action, confidence, issues, picks | `PlaylistAgent._finish` |

The agent calls the recommender's existing functions (`rank`, `build_playlist`, `route`,
`genre_match`) and doesn't change them. The agent layer is additive: all 12 original tests still pass.

### Confidence

```
confidence = 0.7 · quality + 0.3 · depth − 0.08 · (number of warnings)
  quality = mean taste score of the top 5   (how good are the picks we'd hand over?)
  depth   = share of the 5 slots filled by songs scoring ≥ 0.60   (is there real choice?)
```

I chose two simple, explainable signals over a single top score. A single great match (one metal
song) can hide a catalog that has nothing else to offer, and `depth` catches that case.
This is a **heuristic, not a calibrated probability**. It was never fit to real listener feedback (see §6).

### Analyze: what counts as an error vs. a warning

| Check | Level | Effect |
|---|---|---|
| missing field, wrong type (including `bool` as a number, NaN, inf), out of range, text > 40 chars | **error** | `DEFER` immediately, nothing is scored |
| genre has no song in or near it | warning | triggers the one repair; capped at `PROPOSE` |
| mood unknown to the system | warning | −0.08 confidence, blocks `AUTO_QUEUE` |
| high energy + likes acoustic | warning | blocks `AUTO_QUEUE` |
| tempo far from what the energy implies (half/double time allowed) | warning | blocks `AUTO_QUEUE` |
| target valence far from the mood's usual valence | warning | blocks `AUTO_QUEUE` |

## 3. Guardrails (all named constants in `src/agent.py`)

| Guardrail | Value | What it prevents |
|---|---|---|
| `AUTO_THRESHOLD` | 0.75 | acting automatically on a mediocre match |
| `DEFER_THRESHOLD` | 0.50 | recommending when nothing fits |
| `QUEUE_TASTE_FLOOR` / `QUEUE_SIM_FLOOR` | 0.60 / 0.50 | padding a queue with off-taste or off-flow songs |
| `MIN_QUEUE` | 3 | auto-starting a queue too short to be useful |
| `STABILITY_FLOOR` | 0.50 | acting on a #1 pick that flips under tiny profile changes |
| `MAX_TEXT` | 40 chars | oversized free-text values (also keeps log lines small) |
| Repairs are disclosed and capped | `PROPOSE` max | silently changing the user's intent |
| `DEFER` returns **no** recommendations | n/a | a "refusal" that still hands over a ranked list |

## 4. Testing the decisions

`tests/test_agent.py` (36 tests) and `src/agent_eval.py` (16 scenarios) test *decisions*, not just outputs.

* **Scenario harness** (`python -m src.agent_eval`): each scenario has the set of actions a careful
  reviewer would accept. Result: **16/16 correct, 0 unsafe auto-acts, 0 needless asks.**
* **Invariants** (checked on 300 random profiles in the test suite, plus a one-off 3,000-profile fuzz run with 0 violations):
  `AUTO_QUEUE` ⇒ no issues, no repairs, confidence ≥ 0.75, queue ≥ 3, every queued song above both floors;
  `DEFER` ⇒ no recommendations and no queue; `PROPOSE` ⇒ no queue yet.
* **Garbage in**: `None`, ints, lists, NaN, `True` as a number, 500-character strings all return `DEFER`, never an exception.
* **Reflection actually fires** (one-off run, 3,000 random valid profiles, seed 7): the weak-tail cut triggered 547
  times, the short-queue downgrade 162 times, and the fragile-pick downgrade 44 times. Each also has a unit test
  that forces it with `monkeypatch`.
* **Determinism**: same profile in, same decision and trace out, which is what makes the audit log replayable.

Full suite: `pytest` → **48 passed** (12 original + 36 new).

### Sample run (`python -m src.agent_demo`)

```
1. Confident match (your TASTE_PROFILE)          → AUTO_QUEUE  0.91
   reflect: cut 'Iron Cathedral' and everything after it (taste 0.58, similarity 0.48)
   queue: Sunrise City, Rooftop Lights, Glass Circuit, Neon Shrine        (4 songs, not 5)

2. Thin catalog (only one metal song)            → PROPOSE     0.74
   "Start an autoplay queue from these picks?"    (waits for a human)

3. Contradictory (metal, sad, acoustic, 50 BPM)  → DEFER       0.21
   two warnings; "Nothing fits well... I'd rather ask than guess." + clarifying questions

4. Invalid input (energy = 1.7)                  → DEFER       0.00
   "'target_energy' = 1.7 is outside 0.0..1.0."
```

## 5. Failure modes I found, and the mitigation

| Failure mode | How it showed up | Mitigation |
|---|---|---|
| **Confident nonsense**: a ranked list for an incoherent profile | `metal + sad + acoustic` still produced a "top 5" | contradiction warnings + `DEFER` below 0.50 with no recommendations |
| **Padding**: autoplay fills `k` slots even when songs don't fit | queue ended on *Iron Cathedral* for a pop fan | taste and similarity floors cut the tail; short queue is allowed |
| **One-hit coverage**: a perfect #1 hides an empty catalog | one metal song scores 0.94, the rest fall off | `depth` term in confidence → `PROPOSE` instead of auto |
| **Silent repair**: guessing the user's genre without telling them | unknown genre deflates every score | repair is logged, shown as a question, and capped at `PROPOSE` |
| **Fragile #1** | a tiny energy change flips the top song | stability check downgrades `AUTO_QUEUE` |
| **Bad input** | strings, NaN, booleans, huge text | validated before any scoring; `DEFER` |
| **Unreviewable behavior** | n/a | reasoning trace on every decision and a JSONL audit log |

## 6. Limitations (please read)

* **The thresholds are not independent of my test cases.** I looked at the score distribution of ten
  hand-made profiles (`top-5 mean` ≈ 0.85 for normal profiles, ≈ 0.50–0.55 for broken ones) before setting
  0.75 and 0.50, and I wrote the scenario expectations myself. So 16/16 is closer to *"the design is
  self-consistent"* than *"the design generalizes"*. The thin-catalog metal case sits at **0.744 against a
  0.75 line**, so a small weight change would flip it to `AUTO_QUEUE`.
* **Confidence is a heuristic, not a probability.** No real listener has said whether these picks were good. It
  measures how well the *catalog covers the profile*, not whether a person would enjoy the songs.
* **19 songs.** Most "low confidence" outcomes are really "small catalog" outcomes. Only 12% of fully
  random profiles reached `AUTO_QUEUE` in my fuzz run, which is partly because random profiles are incoherent
  and partly because the catalog is tiny.
* **The repair step inflates scores.** After assuming a genre, that song gets full genre credit. That's why a
  repaired profile is never allowed to `AUTO_QUEUE`, but the displayed confidence (0.81 for "polka") is
  higher than the evidence supports.
* **The stability check is shallow.** It uses six fixed nudges. It fired in 44 of 3,000 random profiles, but it
  can't detect fragility in directions it doesn't nudge.
* **Inherited bias.** The genre-adjacency and mood tables are hand-written, so users whose tastes aren't in
  them (anything outside Western pop-adjacent genres) get low confidence and more questions. That's a
  *fairness* cost: those users are asked more and served less.
* **No LLM is involved.** The agent is deterministic rules around a weighted-scoring model. An LLM could
  parse free-text requests into a profile, but its output should pass through the same `analyze` gate, because
  model output is untrusted input.

## 7. Reflection

*(Draft, so edit it into your own words.)* The most useful change was moving the question from "what is the
best song?" to "should I act on my own answer?". The scoring code didn't need to change at all. Most of the value
came from checks around it: refusing to rank an incoherent profile, trimming a queue that drifted, and being
willing to return fewer songs. The surprising part was how often the *unmodified* algorithm was wrong in quiet
ways (the Iron Cathedral tail) that only showed up once I asked what the agent would do with its own output.
I also learned that a threshold is a design decision someone has to defend, and the honest way to defend mine is
to say it was tuned by eye on a small set.

## 8. How to run

```bash
python -m src.agent_demo      # four scenarios with full reasoning traces + audit log
python -m src.agent_eval      # 16-scenario decision evaluation
pytest                        # 48 tests
```
