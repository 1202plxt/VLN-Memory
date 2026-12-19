"""Executed-action metadata for the frozen PanoVLN user message."""

from phase21_temporal_selection import motion

MODES = ("native", "time", "uniform_time", "motion")


def metadata(mode, steps, current, executed, angle):
    """Frame s precedes action s. The available telemetry is exactly [0, current)."""
    if mode not in MODES:
        raise ValueError("Unknown prompt mode")
    if len(executed) != current or any(a not in (1, 2, 3) for a in executed):
        raise ValueError("Expected only executed nonterminal actions up to the current frame")
    if list(steps) != sorted(set(steps)) or any(s < 0 or s >= current for s in steps):
        raise ValueError("Expected strictly ordered past frames")
    if not steps or mode == "native":
        return ""
    ages = [current - s for s in steps]
    if mode == "uniform_time" and len(ages) > 2:
        n = len(ages) - 1
        ages = [round(((n - i) * ages[0] + i * ages[-1]) / n) for i in range(n + 1)]
    text = f"\nHistory ages in executed steps, oldest to newest: {ages}."
    if mode == "motion":
        intervals = [executed[s:] for s in steps]
        forwards = [actions.count(1) for actions in intervals]
        turns = ", ".join(f"{motion(a, angle)[0]:+g}" for a in intervals)
        text += (
            f"\nForward actions since each view: {forwards}."
            f"\nNet heading change in degrees since each view: [{turns}]."
            "\nPositive heading changes indicate left turns."
        )
    return (
        text + "\nUse this motion history to track progress along the instruction."
        if mode == "motion"
        else text + "\nUse these intervals to track progress along the instruction."
    )


def insert_metadata(messages, count, text):
    """Keep all original blocks in order, including the contiguous history images."""
    user = messages[-1]
    content = user["content"]
    images = [i for i, item in enumerate(content) if item["type"] == "image"]
    if user["role"] != "user" or len(images) != count + 1:
        raise ValueError("Selected history does not match the user image placeholders")
    if not text:
        return messages
    at = images[-1] - 1
    if (
        not count
        or images[:-1] != list(range(at - count, at))
        or not content[at].get("text", "").lstrip().startswith("Current observation")
    ):
        raise ValueError("Unexpected PanoVLN history/current boundary")
    updated = [*content[:at], {"type": "text", "text": text}, *content[at:]]
    return [*messages[:-1], {**user, "content": updated}]
