"""Classes, moods and label maps (docs/PLAN.md, section 5). Shared by the whole pipeline."""

from __future__ import annotations

ACTIVITIES = ["still", "walking", "running", "cycling", "vehicle"]
PLACES = ["library", "lecture", "cafeteria", "parking", "other"]
MOODS = ["calm", "relaxed", "energetic", "groove", "commute"]

# SHL: per-sample label code -> our activity (0 Null is discarded).
SHL_ACTIVITY = {1: "still", 2: "walking", 3: "running", 4: "cycling", 5: "vehicle",
                6: "vehicle", 7: "vehicle", 8: "vehicle"}

# room_detail from data/sessions.csv -> place class.
ROOM_TO_PLACE = {
    "snucommons": "lecture",
    "cafeteria": "cafeteria",
    "parking": "parking",
    "biblioteca 7a planta": "library",
}

# Apple Activity.csv (CMMotionActivity) -> our activity, for the baseline (unknown is excluded).
APPLE_ACTIVITY = {"stationary": "still", "walking": "walking", "running": "running",
                  "cycling": "cycling", "automotive": "vehicle"}


def place_from_room(room_detail: str) -> str:
    return ROOM_TO_PLACE.get(room_detail.strip().lower(), "other")


def activity_index(name: str) -> int:
    return ACTIVITIES.index(name)


def place_index(name: str) -> int:
    return PLACES.index(name)


def joint_index(activity: str, place: str) -> int:
    """Joint-state index = activity*5 + place (Types.swift contract)."""
    return activity_index(activity) * len(PLACES) + place_index(place)
