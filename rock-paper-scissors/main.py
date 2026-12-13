"""Predict an opponent's next rock/paper/scissors move."""

import argparse

IDEAL_RESPONSE = {"R": "P", "P": "S", "S": "R"}
_OPPONENT_HISTORY = []
_PLAY_ORDER = {}


def player(prev_play, opponent_history=None, play_order=None):
    """Return the move that counters the opponent's predicted move."""
    if opponent_history is None:
        opponent_history = _OPPONENT_HISTORY
    if play_order is None:
        play_order = _PLAY_ORDER

    if prev_play == "":
        opponent_history.clear()
        play_order.clear()
        return "R"

    opponent_history.append(prev_play)

    if len(opponent_history) >= 3:
        last_two = "".join(opponent_history[-2:])
        transitions = {"R": 0, "P": 0, "S": 0}

        for i in range(len(opponent_history) - 2):
            if "".join(opponent_history[i:i + 2]) == last_two:
                following = opponent_history[i + 2]
                transitions[following] += 1

        if any(transitions.values()):
            predicted = max(transitions, key=transitions.get)
            return IDEAL_RESPONSE[predicted]

    most_common = max(
        ("R", "P", "S"),
        key=lambda move: opponent_history.count(move),
    )
    return IDEAL_RESPONSE[most_common]


def demo(rounds: int) -> None:
    history = []
    score = {"player": 0, "opponent": 0, "tie": 0}
    opponent_history = []
    play_order = {}
    prev_play = ""

    import random

    for _ in range(rounds):
        move = player(prev_play, opponent_history, play_order)
        opponent = random.choice(("R", "P", "S"))
        if move == opponent:
            score["tie"] += 1
        elif move == IDEAL_RESPONSE[opponent]:
            score["player"] += 1
        else:
            score["opponent"] += 1
        history.append((move, opponent))
        prev_play = opponent

    print(f"Rounds: {rounds}")
    print(score)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=100)
    args = parser.parse_args()
    demo(args.rounds)


if __name__ == "__main__":
    main()
