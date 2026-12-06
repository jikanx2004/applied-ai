# 🎵 Music Recommender Simulation + TuneGuard Agent

## Project Summary

A small content-based music recommender (19 songs) with an **agentic layer** added for Module 5.

* **Recommender** (Module 3): a gate tree picks a weight profile, six feature matches score each song,
  a tie-break cascade ranks them, and a similarity-driven walk builds an autoplay queue. See `ALGORITHM.md`.
* **TuneGuard agent** (Module 5): wraps the recommender in an *analyze → evaluate → act → reflect* workflow.
  It decides whether to **auto-start a queue**, **propose picks and ask a human first**, or **defer and ask
  clarifying questions**, and records its reasoning. See **`AGENT.md`** for the full design, guardrails, testing
  and limitations.

## How The System Works

**Songs** use genre, mood, energy, tempo (BPM), valence (brightness) and acousticness (`danceability` is stored but not scored).
**A profile** stores favorite genre and mood, target energy, whether the user likes acoustic sound, and optional
target tempo and valence (derived from energy and mood if missing).

**Scoring.** Target energy routes the user to a branch (HYPE, MELLOW, FOCUS or BALANCED). Each branch has its own weights.
A song's score is the weighted average of six matches, each in [0, 1]. Songs that pass the branch's gates rank first, but nothing is dropped.

**Agent loop.**

```
profile → ANALYZE (validate, find contradictions) → EVALUATE (score catalog, confidence)
        → ACT (AUTO_QUEUE | PROPOSE | DEFER) → REFLECT (stability, trim weak queue tail, disclose repairs)
```

`confidence = 0.7 × mean top-5 score + 0.3 × share of good songs − 0.08 × warnings`. At or above 0.75 with no
warnings the agent queues songs on its own. Between 0.50 and 0.75, or with any warning, it shows picks and waits
for a human. Below 0.50, or with invalid input, it recommends nothing and asks questions.

## Getting Started

```bash
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
python -m src.main          # the original recommender + autoplay walk
python -m src.agent_demo    # the agent: four scenarios with reasoning traces
python -m src.agent_eval    # decision evaluation table
pytest                      # 48 tests
```

## Sample Output

Agent on the profile in `src/main.py` (`python -m src.agent_demo`):

```
ACTION: AUTO_QUEUE   confidence: 0.91
   evaluate: quality 0.87, depth 1.00, warnings 0 -> confidence 0.91
   act: confidence 0.91 >= 0.75, no issues -> AUTO_QUEUE
   reflect: top pick stays #1 under 100% of small profile nudges
   reflect: cut 'Iron Cathedral' and everything after it (taste 0.58, similarity 0.48); a short queue beats a weak one
-- autoplay queue started
   Sunrise City / Rooftop Lights / Glass Circuit / Neon Shrine
```

The same agent on a contradictory profile (metal, sad, acoustic, 50 BPM):

```
ACTION: DEFER   confidence: 0.21
   analyze: warning [energy_vs_acoustic] High energy and a preference for acoustic sound rarely go together...
   analyze: warning [tempo_vs_energy] A tempo of 50 BPM is far from what energy 0.95 usually implies (~155 BPM).
   ? Nothing in the catalog fits this profile well (best match: 'Iron Cathedral' at 0.60). I'd rather ask than guess.
```

## Experiments You Tried

* **Decision scenarios** (`src/agent_eval.py`): 16 profiles (clean, thin-catalog, contradictory, invalid). The agent made the expected decision in 16/16, with 0 unsafe auto-acts. The expectations were written by me, so see the caveat in `AGENT.md` §6.
* **Random fuzzing**: 3,000 random profiles and several garbage inputs. There were 0 invariant violations and no crashes.
* **Reflection triggers**: across 3,000 random valid profiles the weak-tail cut fired 547 times, the short-queue downgrade 162 times, and the fragile-pick downgrade 44 times.
* **What surprised me**: the unmodified algorithm ended my own playlist on a metal song (taste 0.58). The problem only showed up when the agent had to judge its own output.

## Limitations and Risks

* The confidence thresholds were set by eye after looking at ten profiles. The thin-catalog metal case sits at 0.744 against a 0.75 line.
* Confidence measures how well the catalog covers a profile, not whether a listener would enjoy the songs. It has never been checked against real feedback.
* 19 songs means many "low confidence" results are really "tiny catalog" results.
* The genre and mood tables are hand-written, so listeners outside them get more questions and worse service.
* The agent is deterministic rules, with no LLM. See `AGENT.md` §6 for the full list.

## Reflection

Model card: [**model_card.md**](model_card.md). Agent design and reflection: [**AGENT.md**](AGENT.md).
