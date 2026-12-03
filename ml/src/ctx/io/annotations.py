"""Recording-protocol annotation codes (docs/DATA_PROTOCOL.md).

Format: `<place> <activity> <placement>`, for example `lib still hand`.
Each annotation marks the state from that instant until the next one.
Specials: `x` discards the segment up to the next annotation; `test` is only valid in the PILOT.
"""

from __future__ import annotations

from dataclasses import dataclass

PLACE_CODES = {
    "lib": "library",
    "lec": "lecture",
    "caf": "cafeteria",
    "park": "parking",
    "out": "other",
}
ACTIVITY_CODES = {
    "still": "still",
    "walk": "walking",
    "veh": "vehicle",
    "rot": "rot",  # phone rotated in a fixed spot: still for the place, not used for activity
    "run": "running",
    "bike": "cycling",
}
PLACEMENT_CODES = {"hand", "pkt", "tbl", "bag"}


@dataclass(frozen=True)
class Label:
    kind: str  # "state" | "discard" | "test" | "unknown"
    place: str | None = None
    activity: str | None = None
    placement: str | None = None
    raw: str = ""


def parse_annotation(text: object) -> Label:
    raw = "" if text is None else str(text)
    tokens = raw.strip().lower().replace(",", " ").split()
    if tokens == ["x"]:
        return Label("discard", raw=raw)
    if tokens and tokens[0] == "test":
        return Label("test", raw=raw)
    if (
        len(tokens) == 3
        and tokens[0] in PLACE_CODES
        and tokens[1] in ACTIVITY_CODES
        and tokens[2] in PLACEMENT_CODES
    ):
        return Label(
            "state",
            place=PLACE_CODES[tokens[0]],
            activity=ACTIVITY_CODES[tokens[1]],
            placement=tokens[2],
            raw=raw,
        )
    return Label("unknown", raw=raw)
