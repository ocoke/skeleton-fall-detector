"""Shared deterministic streaming alarm state machine."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any


STARTING = "STARTING"; NORMAL = "NORMAL"; WATCH = "WATCH"; FALL_ALARM = "FALL_ALARM"
COOLDOWN = "COOLDOWN"; INSUFFICIENT_POSE = "INSUFFICIENT_POSE"
CAMERA_ERROR = "CAMERA_ERROR"; MODEL_ERROR = "MODEL_ERROR"


@dataclass(frozen=True)
class AlarmPolicy:
    threshold: float
    score_stride_frames: int = 8
    hits_required: int = 1
    history_size: int = 1
    latch_seconds: float = 5.0
    cooldown_seconds: float = 30.0
    minimum_valid_frames: int = 6

    def __post_init__(self):
        if not 0 <= self.threshold <= 1 or self.score_stride_frames <= 0:
            raise ValueError("invalid threshold or score stride")
        if not 1 <= self.hits_required <= self.history_size:
            raise ValueError("hits_required must be within history_size")
        if self.minimum_valid_frames < 0 or self.latch_seconds < 0 or self.cooldown_seconds < self.latch_seconds:
            raise ValueError("invalid quality/latch/cooldown policy")

    def to_dict(self) -> dict[str, Any]: return asdict(self)


class AlarmStateMachine:
    def __init__(self, policy: AlarmPolicy):
        self.policy = policy; self.history: deque[bool] = deque(maxlen=policy.history_size)
        self.latch_until = float("-inf"); self.cooldown_until = float("-inf")
        self.episodes: list[float] = []; self.status = STARTING

    def update(
        self, timestamp: float, probability: float | None, valid_frames: int,
        *, camera_ok: bool = True, model_ok: bool = True,
    ) -> dict[str, Any]:
        now = float(timestamp)
        if not camera_ok: self.status = CAMERA_ERROR
        elif not model_ok: self.status = MODEL_ERROR
        elif now < self.latch_until: self.status = FALL_ALARM
        elif now < self.cooldown_until: self.status = COOLDOWN
        elif valid_frames < self.policy.minimum_valid_frames or probability is None:
            self.history.clear(); self.status = INSUFFICIENT_POSE
        else:
            hit = float(probability) >= self.policy.threshold; self.history.append(hit)
            trigger = len(self.history) == self.policy.history_size and sum(self.history) >= self.policy.hits_required
            if trigger:
                self.episodes.append(now); self.latch_until = now + self.policy.latch_seconds
                self.cooldown_until = now + self.policy.cooldown_seconds; self.history.clear(); self.status = FALL_ALARM
            else: self.status = WATCH if hit or any(self.history) else NORMAL
        return {"timestamp": now, "status": self.status, "probability": probability, "valid_frames": int(valid_frames), "alarm_onset": bool(self.episodes and self.episodes[-1] == now)}


def replay_scores(rows: list[dict[str, Any]], policy: AlarmPolicy) -> tuple[list[dict[str, Any]], list[float]]:
    machine = AlarmStateMachine(policy); timeline = []
    for row in sorted(rows, key=lambda value: (float(value["timestamp"]), str(value.get("clip_id", "")))):
        output = machine.update(float(row["timestamp"]), row.get("probability"), int(row.get("valid_frames", 0)))
        timeline.append({**row, **output})
    return timeline, machine.episodes
