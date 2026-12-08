"""
src/ui/state.py

Shared, cached objects and per-visitor session state. The expensive things (building the database if it is
missing, loading the data, creating the orchestrator) are done once per app, not once per click.

Tests can swap in fakes by putting them in session state:  _orchestrator_override, _history_override.
"""
from __future__ import annotations

import os

import streamlit as st

from config.settings import get_settings
from database.bootstrap import ensure_database
from src.reports.report_store import ReportStore
from src.services.history_store import HistoryStore
from src.services.orchestrator import Conversation, Orchestrator


def max_questions() -> int:
    try:
        return max(1, int(os.getenv("MAX_QUESTIONS_PER_SESSION", "30")))
    except ValueError:
        return 30


@st.cache_resource(show_spinner="Preparing the database...")
def ensure_ready() -> bool:
    """Build the business database if it is missing (hosted apps). Runs once per app."""
    return ensure_database()


@st.cache_resource(show_spinner="Loading the data...")
def _orchestrator() -> Orchestrator:
    ensure_ready()
    return Orchestrator()


@st.cache_resource
def _history() -> HistoryStore:
    return HistoryStore()


@st.cache_resource
def _reports() -> ReportStore:
    return ReportStore()


def orchestrator() -> Orchestrator:
    return st.session_state.get("_orchestrator_override") or _orchestrator()


def history_store() -> HistoryStore:
    return st.session_state.get("_history_override") or _history()


def report_store() -> ReportStore:
    return st.session_state.get("_report_override") or _reports()


def conversation() -> Conversation:
    if "conversation" not in st.session_state:
        st.session_state["conversation"] = Conversation()
    return st.session_state["conversation"]


def analyst_results() -> list:
    if "analyst_results" not in st.session_state:
        st.session_state["analyst_results"] = []
    return st.session_state["analyst_results"]


def reset_conversation() -> None:
    st.session_state["conversation"] = Conversation()
    st.session_state["analyst_results"] = []


def questions_asked() -> int:
    return int(st.session_state.get("questions_asked", 0))


def questions_left() -> int:
    return max(0, max_questions() - questions_asked())


def count_question() -> None:
    st.session_state["questions_asked"] = questions_asked() + 1


def model_label() -> str:
    s = get_settings()
    return f"{s.llm_provider} / {s.llm_model}"
