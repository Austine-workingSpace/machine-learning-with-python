def player(prev_play, opponent_history=[], play_order={}):
    if prev_play == "":
        opponent_history.clear()
        play_order.clear()
        return "R"

    opponent_history.append(prev_play)

    ideal_response = {"P": "S", "R": "P", "S": "R"}

    # Need enough history to form a 3-move pattern + 1 next move
    window = 3
    if len(opponent_history) > window:
        pattern = "".join(opponent_history[-(window + 1):-1])
        next_move = opponent_history[-1]

        if pattern not in play_order:
            play_order[pattern] = {"R": 0, "P": 0, "S": 0}
        play_order[pattern][next_move] += 1

        recent_pattern = "".join(opponent_history[-window:])
        # Look for matching patterns of length `window`
        candidates = {
            f"{recent_pattern}{m}": play_order.get(f"{recent_pattern}{m}", {}).get(m, 0)
            for m in ("R", "P", "S")
        }

    # Predict using 2-move transitions if enough history exists
    if len(opponent_history) >= 3:
        last_two = "".join(opponent_history[-2:])
        transitions = {"R": 0, "P": 0, "S": 0}

        for i in range(len(opponent_history) - 2):
            if "".join(opponent_history[i:i + 2]) == last_two:
                following = opponent_history[i + 2]
                transitions[following] += 1

        if any(transitions.values()):
            predicted = max(transitions, key=transitions.get)
            return ideal_response[predicted]

    # Fallback: counter the opponent's most frequent move so far
    most_common = max(("R", "P", "S"), key=lambda m: opponent_history.count(m))
    return ideal_response[most_common]