"""AI Business Analyst: ask questions in plain English; follow-up questions keep their context."""
import streamlit as st

from src.ui import state, theme
from src.ui.components import EXAMPLE_QUESTIONS, render_result

theme.apply_page("AI Analyst", "💬")
state.ensure_ready()
orch, store, convo, results = state.orchestrator(), state.history_store(), state.conversation(), state.analyst_results()

st.title("AI Business Analyst")
st.caption("Ask in plain English. Follow-up questions such as 'and in 2025?' use the earlier SQL as context.")

with st.sidebar:
    st.subheader("Try an example")
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        if st.button(q, key=f"example-{i}"):
            st.session_state["pending_question"] = q
    st.divider()
    if st.button("Clear conversation", key="clear-conversation"):
        state.reset_conversation()
        st.rerun()
    st.caption(f"Questions this session: {state.questions_asked()} of {state.max_questions()}")
    st.caption(f"Model: {state.model_label()}")

for i, r in enumerate(results):
    with st.chat_message("user"):
        st.markdown(r.question)
    with st.chat_message("assistant"):
        render_result(r, key=f"turn-{i}")

question = st.chat_input("Ask a question, for example: Why did revenue decrease in March?")
question = question or st.session_state.pop("pending_question", None)
if question:
    if state.questions_left() <= 0:
        st.warning("This session has reached its question limit. Please come back later.")
        st.stop()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Analysing your question..."):
            result = orch.ask(question, convo)
        render_result(result, key=f"turn-{len(results)}")
    results.append(result)
    state.count_question()
    store.add(result)
