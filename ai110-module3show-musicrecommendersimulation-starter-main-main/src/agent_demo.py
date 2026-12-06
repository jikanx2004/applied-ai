"""
Demo: `python -m src.agent_demo`
Runs the agent on four profiles that show the three possible actions, printing its reasoning trace.
The audit log is written to logs/agent_decisions.jsonl.
"""
from pathlib import Path

from src.agent import Action, PlaylistAgent
from src.main import CHILL_ACOUSTIC, SONGS_CSV, TASTE_PROFILE
from src.recommender import load_songs

LOG = Path(__file__).resolve().parents[1] / "logs" / "agent_decisions.jsonl"

DEMOS = [
    ("1. Confident match (your TASTE_PROFILE)", TASTE_PROFILE, "Gym Hero"),
    ("2. Thin catalog (only one metal song)",
     {"favorite_genre": "metal", "favorite_mood": "triumphant", "target_energy": 0.95,
      "likes_acoustic": False}, None),
    ("3. Contradictory profile (metal, sad, acoustic, tempo 50)",
     {"favorite_genre": "metal", "favorite_mood": "sad", "target_energy": 0.95,
      "target_tempo_bpm": 50, "target_valence": 0.1, "likes_acoustic": True}, None),
    ("4. Invalid input (energy = 1.7)",
     {"favorite_genre": "pop", "favorite_mood": "happy", "target_energy": 1.7,
      "likes_acoustic": False}, None),
]


def show(title: str, decision) -> None:
    print("=" * 78)
    print(title)
    print(f"ACTION: {decision.action.value}   confidence: {decision.confidence:.2f}")
    print("-- reasoning trace")
    for line in decision.trace:
        print(f"   {line}")
    if decision.recommendations:
        print("-- picks")
        for r in decision.recommendations[:3]:
            print(f"   {r['title']} ({r['genre']}) {r['score']:.2f}: {r['why']}")
    if decision.queue:
        print("-- autoplay queue started")
        for q in decision.queue:
            print(f"   {q['title']} (similarity {q['similarity']:.2f}, taste {q['taste']:.2f})")
    if decision.questions:
        print("-- questions for the human")
        for q in decision.questions:
            print(f"   ? {q}")


def main() -> None:
    agent = PlaylistAgent(load_songs(str(SONGS_CSV)), log_path=str(LOG))
    for title, profile, seed in DEMOS:
        show(title, agent.run(profile, seed_title=seed))
    # Human-in-the-loop: the thin-catalog case is PROPOSE, so a person confirms and the queue is built.
    d = agent.run(DEMOS[1][1])
    if d.action is Action.PROPOSE:
        show("2b. After the human confirms the metal PROPOSE", agent.confirm(d))
    print(f"\nAudit log: {LOG}")


if __name__ == "__main__":
    main()
