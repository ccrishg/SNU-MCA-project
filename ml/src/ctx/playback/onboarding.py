"""Default onboarding lookup table (joint state -> mood), per docs/PLAN.md section 5.

Activity -> mood: still->calm, walking->relaxed, running->energetic, cycling->groove, vehicle->commute.
When the activity is still or walking, the place overrides: library->calm, lecture->calm,
cafeteria->relaxed, parking->commute. `other` does not override.
"""

from __future__ import annotations

from ctx.labels import ACTIVITIES, MOODS, PLACES, joint_index

ACTIVITY_MOOD = {"still": "calm", "walking": "relaxed", "running": "energetic",
                 "cycling": "groove", "vehicle": "commute"}
PLACE_OVERRIDE = {"library": "calm", "lecture": "calm", "cafeteria": "relaxed", "parking": "commute"}
OVERRIDE_ACTIVITIES = {"still", "walking"}


def default_lut() -> list[int]:
    """Returns 25 mood indices, indexed by joint_index(activity, place)."""
    lut = [0] * (len(ACTIVITIES) * len(PLACES))
    for a in ACTIVITIES:
        for p in PLACES:
            mood = ACTIVITY_MOOD[a]
            if a in OVERRIDE_ACTIVITIES and p in PLACE_OVERRIDE:
                mood = PLACE_OVERRIDE[p]
            lut[joint_index(a, p)] = MOODS.index(mood)
    return lut


def onboarding_config() -> dict:
    return {
        "activity_mood": ACTIVITY_MOOD,
        "place_override": PLACE_OVERRIDE,
        "override_activities": sorted(OVERRIDE_ACTIVITIES),
        "mood_for_state": default_lut(),
    }
