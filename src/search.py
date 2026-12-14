"""Module 6: Hill Climbing search for good settings (use VALIDATION data only)."""

CONFIDENCE = [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.60]
STOP = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


def hill_climb(score, start=(2, 1)):
    """State = (confidence position, stop position).
    Look at the neighbours, move to the best one, stop when none is better."""
    current = start
    current_score = score(CONFIDENCE[current[0]], STOP[current[1]])
    history = [(CONFIDENCE[current[0]], STOP[current[1]], current_score)]
    while True:
        i, j = current
        neighbours = [(a, b)
                      for a, b in [(i-1, j), (i+1, j), (i, j-1), (i, j+1)]
                      if 0 <= a < len(CONFIDENCE) and 0 <= b < len(STOP)]
        scores = [score(CONFIDENCE[a], STOP[b]) for a, b in neighbours]
        if max(scores) <= current_score:
            return history              # the last entry is the best found
        current_score = max(scores)
        current = neighbours[scores.index(current_score)]
        history.append((CONFIDENCE[current[0]], STOP[current[1]], current_score))


def score_result(stats, minimum_trades=20):
    """Higher is better: return minus drawdown. Too few trades is penalised."""
    if stats["trades"] < minimum_trades:
        return -1000 + stats["trades"]
    return stats["return_%"] - stats["max_drawdown_%"]
