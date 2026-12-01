"""
app.py — Streamlit UI for the Multi-Agent Research System
Run with:  streamlit run app.py
Place this file in the same folder as agents.py, pipeline.py and tools.py.
"""

import time
from datetime import datetime

import streamlit as st

from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain


# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔬",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem;}
      .step-card {
          padding: 0.9rem 1rem; border-radius: 10px;
          border: 1px solid rgba(128,128,128,0.25); margin-bottom: 0.5rem;
      }
      .muted {opacity: 0.7; font-size: 0.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def to_text(obj) -> str:
    """Convert agent/chain outputs (str, AIMessage, dict) into plain text."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    # LangChain messages: .text may be a property (new) or a method (old)
    text_attr = getattr(obj, "text", None)
    if text_attr is not None:
        value = text_attr() if callable(text_attr) else text_attr
        if value:
            return str(value)
    content = getattr(obj, "content", None)
    if content is not None:
        if isinstance(content, list):  # list of content blocks
            return "\n".join(
                b.get("text", "") if isinstance(b, dict) else str(b) for b in content
            )
        return str(content)
    if isinstance(obj, dict):
        for key in ("output", "text", "content"):
            if key in obj:
                return str(obj[key])
    return str(obj)


def last_message_text(result: dict) -> str:
    """Get the text of the last message returned by an agent."""
    return to_text(result["messages"][-1])


def build_markdown_export(topic: str, state: dict) -> str:
    return (
        f"# Research Report: {topic}\n\n"
        f"_Generated on {datetime.now():%d %b %Y, %I:%M %p}_\n\n"
        f"## Final Report\n\n{state.get('report', '')}\n\n"
        f"## Critic Feedback\n\n{state.get('feedback', '')}\n\n"
        f"---\n\n## Appendix A — Search Results\n\n{state.get('search_results', '')}\n\n"
        f"## Appendix B — Scraped Content\n\n{state.get('scraped_content', '')}\n"
    )


# ─────────────────────────────────────────────
# Pipeline (same steps as pipeline.py, with live UI updates)
# ─────────────────────────────────────────────
def run_pipeline_with_ui(topic: str, scrape_chars: int) -> dict:
    state = {}
    progress = st.progress(0, text="Starting research pipeline...")
    timings = {}

    # Step 1 — Search agent
    with st.status("🔎 Step 1 — Search agent is finding sources...", expanded=False) as s:
        t0 = time.time()
        search_agent = build_search_agent()
        search_result = search_agent.invoke(
            {"messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]}
        )
        state["search_results"] = last_message_text(search_result)
        timings["Search"] = time.time() - t0
        st.markdown(state["search_results"][:1500] + ("..." if len(state["search_results"]) > 1500 else ""))
        s.update(label=f"✅ Step 1 — Search complete ({timings['Search']:.1f}s)", state="complete")
    progress.progress(25, text="Search done. Reading sources...")

    # Step 2 — Reader agent
    with st.status("📖 Step 2 — Reader agent is scraping the best source...", expanded=False) as s:
        t0 = time.time()
        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        f"Based on the following search results about '{topic}', "
                        f"pick the most relevant URL and scrape it for deeper content.\n\n"
                        f"Search Results:\n{state['search_results'][:scrape_chars]}",
                    )
                ]
            }
        )
        state["scraped_content"] = last_message_text(reader_result)
        timings["Reader"] = time.time() - t0
        st.markdown(state["scraped_content"][:1500] + ("..." if len(state["scraped_content"]) > 1500 else ""))
        s.update(label=f"✅ Step 2 — Scraping complete ({timings['Reader']:.1f}s)", state="complete")
    progress.progress(50, text="Scraping done. Writing report...")

    # Step 3 — Writer chain
    with st.status("✍️ Step 3 — Writer is drafting the report...", expanded=False) as s:
        t0 = time.time()
        research_combined = (
            f"SEARCH RESULTS: \n {state['search_results']} \n\n"
            f"DETAILED SCRAPED CONTENT: \n {state['scraped_content']}"
        )
        state["report"] = to_text(
            writer_chain.invoke({"topic": topic, "research": research_combined})
        )
        timings["Writer"] = time.time() - t0
        s.update(label=f"✅ Step 3 — Report drafted ({timings['Writer']:.1f}s)", state="complete")
    progress.progress(75, text="Report ready. Critic is reviewing...")

    # Step 4 — Critic chain
    with st.status("🧐 Step 4 — Critic is reviewing the report...", expanded=False) as s:
        t0 = time.time()
        state["feedback"] = to_text(critic_chain.invoke({"report": state["report"]}))
        timings["Critic"] = time.time() - t0
        s.update(label=f"✅ Step 4 — Review complete ({timings['Critic']:.1f}s)", state="complete")
    progress.progress(100, text="All agents finished ✅")

    state["timings"] = timings
    return state


# ─────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []  # list of {"topic", "state", "time"}
if "current" not in st.session_state:
    st.session_state.current = None


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    scrape_chars = st.slider(
        "Search-result characters sent to Reader",
        min_value=400, max_value=3000, value=800, step=100,
        help="pipeline.py uses 800. Higher = more context for picking a URL.",
    )

    st.divider()
    st.header("🤖 Agents")
    st.markdown(
        """
        1. **Search Agent** — finds sources  
        2. **Reader Agent** — scrapes the best URL  
        3. **Writer** — drafts the report  
        4. **Critic** — reviews & scores it
        """
    )

    st.divider()
    st.header("🕘 History")
    if not st.session_state.history:
        st.caption("No research run yet.")
    for i, item in enumerate(reversed(st.session_state.history)):
        idx = len(st.session_state.history) - 1 - i
        if st.button(f"{item['topic'][:40]}", key=f"hist_{idx}", use_container_width=True):
            st.session_state.current = st.session_state.history[idx]
    if st.session_state.history and st.button("🗑️ Clear history", use_container_width=True):
        st.session_state.history = []
        st.session_state.current = None
        st.rerun()


# ─────────────────────────────────────────────
# Main area
# ─────────────────────────────────────────────
st.title("🔬 Multi-Agent Research System")
st.markdown(
    '<p class="muted">Search → Read → Write → Critique — four AI agents working together on your topic.</p>',
    unsafe_allow_html=True,
)

with st.form("research_form"):
    topic = st.text_input(
        "Research topic",
        placeholder="e.g. Latest advancements in 6G optical fiber communication",
    )
    submitted = st.form_submit_button("🚀 Start Research", type="primary", use_container_width=True)

if submitted:
    if not topic.strip():
        st.warning("Please enter a research topic.")
    else:
        try:
            state = run_pipeline_with_ui(topic.strip(), scrape_chars)
            entry = {"topic": topic.strip(), "state": state, "time": datetime.now()}
            st.session_state.history.append(entry)
            st.session_state.current = entry
            st.success("Research complete!")
        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            st.exception(e)


# ─────────────────────────────────────────────
# Results
# ─────────────────────────────────────────────
current = st.session_state.current
if current:
    state = current["state"]
    st.divider()
    st.subheader(f"📄 Results: {current['topic']}")

    timings = state.get("timings", {})
    if timings:
        cols = st.columns(len(timings) + 1)
        for col, (name, secs) in zip(cols, timings.items()):
            col.metric(f"{name} time", f"{secs:.1f}s")
        cols[-1].metric("Total", f"{sum(timings.values()):.1f}s")

    tab_report, tab_feedback, tab_search, tab_scraped = st.tabs(
        ["📝 Final Report", "🧐 Critic Feedback", "🔎 Search Results", "📖 Scraped Content"]
    )

    with tab_report:
        st.markdown(state.get("report", "_No report generated._"))
    with tab_feedback:
        st.markdown(state.get("feedback", "_No feedback generated._"))
    with tab_search:
        st.markdown(state.get("search_results", "_No search results._"))
    with tab_scraped:
        st.markdown(state.get("scraped_content", "_No scraped content._"))

    st.divider()
    safe_name = "".join(c if c.isalnum() else "_" for c in current["topic"])[:50]
    c1, c2 = st.columns(2)
    c1.download_button(
        "⬇️ Download full report (.md)",
        data=build_markdown_export(current["topic"], state),
        file_name=f"research_{safe_name}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    c2.download_button(
        "⬇️ Download report only (.txt)",
        data=state.get("report", ""),
        file_name=f"report_{safe_name}.txt",
        mime="text/plain",
        use_container_width=True,
    )