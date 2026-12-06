# 🎧 Model Card: Music Recommender Simulation + TuneGuard

## 1. Model Name

**TuneGuard 1.0**: a rule-based music recommender wrapped in a decision-making agent.

---

## 2. Intended Use

Generates a ranked list of songs and (when confident) an autoplay queue from a listener profile (favorite genre and
mood, target energy, acoustic preference, optional tempo and valence). It assumes the listener can describe
their taste in those fields and that taste is stable over a session. This is a **classroom simulation** on a 19-song
catalog, not a product for real listeners. The agent decides between **acting** (start a queue), **asking**
(propose picks, wait for confirmation) and **refusing** (no recommendation, ask clarifying questions).

---

## 3. How the Model Works

Each song is compared to the listener's profile on six things: genre, mood, energy, tempo, brightness
(valence) and how acoustic it sounds. Genre and mood get partial credit for close matches (lofi is near ambient,
happy is near euphoric). Tempo treats half-time and double-time as close. A listener who wants high energy is
weighted toward energy and tempo, a calm acoustic listener toward acoustic sound and mood, and so on. The weighted
average is the song's score, from 0 to 1. Songs are ranked by score, with ties broken by genre, then tempo.

For autoplay, each next song is picked for how well it flows from the *previous* song and how well it fits the
listener's taste, with a small penalty for repeating an artist.

**What the agent adds.** Before recommending, it checks the profile for errors and contradictions (energy above 1,
high energy with a love of acoustic music, a 50 BPM target at energy 0.95). It computes a confidence from the quality
and depth of the best matches. Above 0.75 with no warnings it acts alone, between 0.50 and 0.75 it asks first,
and below 0.50 it refuses and asks questions. After deciding, it critiques itself: it checks that the top pick
survives small profile changes and cuts any queue songs that don't fit taste or flow. It writes its reasoning
and each decision to a log.

**Changes from the starter:** a gate-tree scoring rule, a tie-break ranking cascade, a similarity-driven playlist
walk, and the agent layer on top.

---

## 4. Data

19 songs in `data/songs.csv`, one to three per genre (lofi has 3; metal, reggae, classical, rap and r&b have one each).
15 genres and 15 moods are represented. No songs were added or removed. Missing from the data: lyrics, language,
artist popularity, era, cultural context, and any listening history. A catalog this small means a one-song genre
has no good neighbors, which lowers confidence for fans of that genre.

---

## 5. Strengths

* Profiles that match well-covered styles (lofi/chill, pop/happy, classical/peaceful) get confident, sensible
  picks and a flowing queue. Every pick comes with a plain-language reason.
* The agent refuses to produce a ranking for invalid or incoherent profiles, and says exactly why.
* It returns a shorter queue instead of padding with songs that don't fit (it trims my own playlist from 5 to 4).
* Every decision is deterministic and replayable from the audit log and reasoning trace.

---

## 6. Limitations and Bias

* **Thresholds were tuned by eye** on ten profiles; the thin-catalog metal case is at 0.744 vs the 0.75 line.
* **Confidence ≠ listener satisfaction.** It measures catalog coverage of the profile and was never compared to real feedback.
* **Hand-written genre/mood tables** encode one view of music. Listeners whose tastes sit outside them (many
  non-Western or niche genres) get lower confidence, more questions and fewer auto-queues. That is a fairness cost.
* **Uneven neighbors.** Genres with more entries in the adjacency tables or shared name tokens (pop, indie pop, k-pop, j-pop) get more partial credit than genres with none (reggae, rap), so confidence is uneven across tastes.
* **The unknown-genre repair** gives the assumed genre full credit, so displayed confidence is optimistic. This
  is why it is capped at "ask first".
* **No danceability, lyrics, language or era.** Two songs that feel very different can look identical to the model.
* **Over-asking risk.** A cautious agent can annoy users, and I did not measure how often real listeners would find the questions unnecessary.

---

## 7. Evaluation

* **Profiles tested:** 16 hand-written scenarios (clean, thin-catalog, contradictory, nonsense, and 7 invalid-input
  cases), 3,000 random profiles, and 6 garbage inputs (`None`, ints, lists, ...).
* **What I looked for:** the *decision* (act / ask / refuse), not only the songs. In particular, **unsafe auto-acts**
  (queued when a human wouldn't want that) and **needless asks**.
* **Results:** 16/16 expected decisions, 0 unsafe auto-acts, 0 needless asks; 0 invariant violations and 0 crashes in
  fuzzing; 48 tests pass (12 original + 36 new).
* **What surprised me:** the original algorithm ended my own playlist on a metal song with taste 0.58, which I
  hadn't noticed until the agent had to judge its own queue. All three reflection checks also fire often on valid
  profiles (weak-tail cut 547 / 3,000), so they're doing real work.
* **Caveat:** I wrote both the thresholds and the expected answers, so these results show internal consistency, not
  generalization. Independent labels from real listeners are the missing step.

---

## 8. Future Work

* Collect real accept/skip feedback and **calibrate** confidence against it (and re-pick the thresholds on held-out data).
* A bigger, more diverse catalog, and a data-driven (not hand-written) genre/mood similarity.
* Let an LLM turn free-text requests ("rainy-day study music") into a profile, with its output passing through the
  same `analyze` gate, since model output is untrusted input.
* Ask *one* targeted question instead of a list when deferring, and remember the answers within a session.
* Diversity among the top results and explanations that mention what the agent was unsure about.

---

## 9. Personal Reflection

*(Draft: rewrite in your own words.)* Adding the agent taught me that the hard part is not scoring songs, it is
deciding when the score should be trusted. The scoring code never changed, but wrapping it with validation,
confidence, a human check and a self-critique step changed how the whole system behaves. I was surprised that my
own recommender had a quiet flaw (a weak last song in the queue) that I only found by asking what the agent would do
with its own output. It also made me more skeptical of music apps: when one never says "I don't know", it is
probably hiding low confidence, and the people whose taste isn't well represented are the ones who pay for it.
