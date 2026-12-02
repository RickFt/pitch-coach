"""Domain model: Coach session — pure Python, no framework deps."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from src.domain.pitch import PitchAnalysis, PitchContext


@dataclass
class LiveSignals:
    """Real-time speech quality signals extracted from a transcript."""
    mode:               str   = "standard"
    word_count:         int   = 0
    filler_count:       int   = 0
    filler_ratio_pct:   float = 0.0
    hesitation_repeats: int   = 0
    weak_marker_count:  int   = 0
    rhetorical_question: bool = False
    likely_pause:       bool  = False
    jury_interrupt:     bool  = False
    interrupt_reason:   Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "mode":               self.mode,
            "word_count":         self.word_count,
            "filler_count":       self.filler_count,
            "filler_ratio_pct":   self.filler_ratio_pct,
            "hesitation_repeats": self.hesitation_repeats,
            "weak_marker_count":  self.weak_marker_count,
            "rhetorical_question": self.rhetorical_question,
            "likely_pause":       self.likely_pause,
            "jury_interrupt":     self.jury_interrupt,
            "interrupt_reason":   self.interrupt_reason,
        }


@dataclass
class CoachRebound:
    """Structured coach response after analysing a pitch turn."""
    ack:              str
    next_question:    str
    missing_elements: list[dict]  = field(default_factory=list)
    critical_points:  list[str]   = field(default_factory=list)
    advice:           list[str]   = field(default_factory=list)
    transcript_excerpt: str       = ""

    def as_dict(self) -> dict:
        return {
            "ack":                self.ack,
            "next_question":      self.next_question,
            "missing_elements":   self.missing_elements,
            "critical_points":    self.critical_points,
            "advice":             self.advice,
            "transcript_excerpt": self.transcript_excerpt,
        }


@dataclass
class CoachTurn:
    """One Q&A turn in a coach session."""
    turn_index:   int
    turn_kind:    str                    # "pitch_live" | "qa"
    transcript:   str
    raw_transcript: str                  = ""
    correction_method: Optional[str]     = None
    speech_quality:    dict              = field(default_factory=dict)
    analysis:          Optional[PitchAnalysis] = None
    live_signals:      Optional[LiveSignals]   = None
    coach_rebound:     Optional[CoachRebound]  = None
    nonverbal:         Optional[dict]          = None
    audio_path:        Optional[str]           = None
    video_path:        Optional[str]           = None
    ts:                int                     = field(default_factory=lambda: int(time.time()))

    def as_dict(self) -> dict:
        payload: dict = {
            "turn_index":                 self.turn_index,
            "turn_kind":                  self.turn_kind,
            "transcript":                 self.transcript,
            "raw_transcript":             self.raw_transcript,
            "transcript_correction_method": self.correction_method,
            "speech_quality":             self.speech_quality,
            "ts":                         self.ts,
        }
        if self.analysis is not None:
            payload["analysis"] = self.analysis.as_content_payload()
            if self.nonverbal is not None:
                payload["analysis"]["nonverbal"] = self.nonverbal
        if self.live_signals is not None:
            payload["live_signals"] = self.live_signals.as_dict()
        if self.coach_rebound is not None:
            payload["coach_rebound"] = self.coach_rebound.as_dict()
        if self.audio_path is not None:
            payload["audio_path"] = self.audio_path
        if self.video_path is not None:
            payload["video_path"] = self.video_path
        return payload


@dataclass
class CoachSession:
    """In-memory state of one active coaching session."""
    session_id:      str
    user_id:         str
    scenario:        str          = ""
    vertical:        str          = "investor_pitch"
    language:        str          = "fr"
    session_mode:    str          = "standard"   # "standard" | "live_training"
    session_phase:   str          = "pitch"      # "pitch" | "qa"
    turns:           list[CoachTurn]   = field(default_factory=list)
    question_history: list[str]        = field(default_factory=list)
    asked_dimensions: list[str]        = field(default_factory=list)
    next_question:   str               = ""
    nonverbal_frames: list[dict]       = field(default_factory=list)
    live_stream:     dict              = field(default_factory=dict)
    pipeline_trace:  list[dict]        = field(default_factory=list)
    created_at:      int               = field(default_factory=lambda: int(time.time()))
    pitch_context:   PitchContext      = field(default_factory=PitchContext)

    # ── Convenience helpers ──────────────────────────────────────────────────

    def append_turn(self, turn: CoachTurn) -> None:
        self.turns.append(turn)
        q = (turn.coach_rebound.next_question if turn.coach_rebound else "").strip()
        if q:
            self.next_question = q
            self.question_history = (self.question_history + [q])[-8:]
        if self.session_mode == "live_training" and turn.turn_kind == "pitch_live":
            self.session_phase = "qa"

    def reset_stream_state(self, last_transcript: str) -> None:
        self.live_stream.update({
            "chunk_count": 0,
            "latest_transcript": "",
            "cumulative_transcript": "",
            "updated_at": int(time.time()),
            "last_final_transcript": last_transcript,
        })

    def append_trace(self, name: str, status: str = "ok", **details) -> dict:
        entry = {"name": name, "status": status, "ts": int(time.time()), **details}
        self.pipeline_trace.append(entry)
        return entry

    @classmethod
    def from_dict(cls, d: dict) -> "CoachSession":
        """Lightweight reconstruction from a session dict — used for domain scoring only.
        Turns are converted to minimal CoachTurn stubs (analysis=None) unless full
        PitchAnalysis objects are present.
        """
        turns: list[CoachTurn] = []
        for t in d.get("turns") or []:
            if isinstance(t, CoachTurn):
                turns.append(t)
            elif isinstance(t, dict):
                turns.append(CoachTurn(
                    turn_index=int(t.get("turn_index") or 0),
                    turn_kind=str(t.get("turn_kind") or "qa"),
                    transcript=str(t.get("transcript") or ""),
                ))
        ctx_raw = d.get("pitch_context")
        pitch_context = PitchContext.from_dict(ctx_raw) if isinstance(ctx_raw, dict) else PitchContext()
        return cls(
            session_id=str(d.get("session_id") or ""),
            user_id=str(d.get("user_id") or ""),
            vertical=str(d.get("vertical") or "investor_pitch"),
            session_mode=str(d.get("session_mode") or "standard"),
            session_phase=str(d.get("session_phase") or "qa"),
            turns=turns,
            question_history=list(d.get("question_history") or []),
            asked_dimensions=list(d.get("asked_dimensions") or []),
            next_question=str(d.get("next_question") or ""),
            pipeline_trace=list(d.get("pipeline_trace") or []),
            created_at=int(d.get("created_at") or 0),
            pitch_context=pitch_context,
        )

    def to_dict(self) -> dict:
        return {
            "session_id":      self.session_id,
            "user_id":         self.user_id,
            "scenario":        self.scenario,
            "vertical":        self.vertical,
            "language":        self.language,
            "session_mode":    self.session_mode,
            "session_phase":   self.session_phase,
            "turns":           [t.as_dict() for t in self.turns],
            "question_history": self.question_history,
            "asked_dimensions": self.asked_dimensions,
            "next_question":   self.next_question,
            "nonverbal_frames": self.nonverbal_frames,
            "live_stream":     self.live_stream,
            "pipeline_trace":  self.pipeline_trace,
            "created_at":      self.created_at,
            "pitch_context":   self.pitch_context.to_dict(),
        }
