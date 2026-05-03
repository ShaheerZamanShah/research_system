"""
frontend/streamlit_app.py
Production-grade Streamlit UI for the Autonomous Research System.
"""

from __future__ import annotations

import os
import sys
import time
import json

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Research Intelligence System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
  }
  h1, h2, h3 { font-family: 'DM Serif Display', serif; }

  .main { background: #0e1117; }
  
  /* Hero */
  .hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3rem;
    background: linear-gradient(135deg, #e8d5b7 0%, #f5c518 50%, #e8d5b7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
    line-height: 1.1;
  }
  .hero-sub {
    color: #8892a4;
    font-size: 1.05rem;
    font-weight: 300;
    letter-spacing: 0.02em;
  }

  /* Cards */
  .card {
    background: #161b27;
    border: 1px solid #1e2535;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
  }
  .card-accent {
    border-left: 3px solid #f5c518;
  }

  /* Agent step */
  .agent-step {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.6rem 1rem;
    border-radius: 8px;
    margin-bottom: 0.4rem;
    font-size: 0.88rem;
  }
  .step-done { background: #0d2118; border: 1px solid #1a4030; color: #4caf77; }
  .step-active { background: #1a1500; border: 1px solid #3d3000; color: #f5c518; }
  .step-pending { background: #111420; border: 1px solid #1e2535; color: #4a5568; }

  /* Source badge */
  .source-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 4px;
  }
  .badge-arxiv { background: #0d2118; color: #4caf77; border: 1px solid #1a4030; }
  .badge-web { background: #0d1a2a; color: #4a9eff; border: 1px solid #1a3050; }
  .badge-memory { background: #1a0d2a; color: #b47aff; border: 1px solid #3d1a60; }

  /* Metric */
  .metric-box {
    text-align: center;
    padding: 1rem;
    background: #111420;
    border-radius: 8px;
    border: 1px solid #1e2535;
  }
  .metric-value { font-size: 1.8rem; font-weight: 600; color: #f5c518; }
  .metric-label { font-size: 0.75rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.08em; }

  /* Report */
  .report-container {
    background: #0e1117;
    border: 1px solid #1e2535;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    line-height: 1.7;
    font-size: 0.95rem;
    color: #cbd5e1;
  }
  .report-container h1 { color: #f5c518; font-size: 1.8rem; margin-bottom: 0.5rem; }
  .report-container h2 { color: #e2e8f0; font-size: 1.25rem; margin-top: 1.5rem; border-bottom: 1px solid #1e2535; padding-bottom: 0.3rem; }
  
  /* Buttons */
  div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #f5c518, #d4a017);
    color: #0e1117;
    font-weight: 600;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    font-size: 1rem;
    transition: all 0.2s;
  }
  div[data-testid="stButton"] > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(245,197,24,0.3);
  }

  /* Input */
  div[data-testid="stTextArea"] textarea {
    background: #161b27 !important;
    border: 1px solid #2d3748 !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-family: 'DM Sans', sans-serif !important;
  }
  
  /* Expander */
  details { border: 1px solid #1e2535 !important; border-radius: 8px !important; }
</style>
""", unsafe_allow_html=True)


# ─── Session State ────────────────────────────────────────────────────────────

def init_session():
    defaults = {
        "result": None,
        "running": False,
        "history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()


# ─── Pipeline (cached per session) ───────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_pipeline():
    """Load the full research pipeline once and cache it."""
    from app.main import get_research_pipeline
    return get_research_pipeline()


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<p class="hero-title" style="font-size:1.6rem;">⚙️ Settings</p>', unsafe_allow_html=True)
    
    max_iter = st.slider("Max Reflection Loops", 1, 5, 3)
    force_research = st.checkbox(
        "Force research pipeline",
        value=False,
        help="Skip intent detection and always run the full multi-agent pipeline.",
    )
    
    st.divider()
    st.markdown("**Agent Pipeline**")
    
    agents = ["🗂️ Planner", "🔍 Retriever", "🏆 Reranker", "🧐 Critic", "✍️ Writer"]
    for a in agents:
        st.markdown(f'<div class="agent-step step-pending">{a}</div>', unsafe_allow_html=True)

    st.divider()
    
    if st.session_state.history:
        st.markdown("**Recent Queries**")
        for i, q in enumerate(reversed(st.session_state.history[-5:])):
            st.caption(f"• {q[:50]}…" if len(q) > 50 else f"• {q}")


# ─── Hero ─────────────────────────────────────────────────────────────────────

st.markdown(
    '<h1 class="hero-title">Research Intelligence<br>System</h1>',
    unsafe_allow_html=True
)
st.markdown(
    '<p class="hero-sub">Multi-agent AI · Hybrid RAG · Source-grounded reports</p>',
    unsafe_allow_html=True
)
st.markdown("---")


# ─── Input ────────────────────────────────────────────────────────────────────

col_input, col_btn = st.columns([5, 1])

with col_input:
    query = st.text_area(
        "Research Query",
        placeholder="e.g. What are the latest breakthroughs in quantum error correction?",
        height=80,
        label_visibility="collapsed",
    )

with col_btn:
    st.write("")
    st.write("")
    run_btn = st.button("Research →", use_container_width=True)


# ─── Run Pipeline ─────────────────────────────────────────────────────────────

if run_btn and query.strip():
    st.session_state.running = True
    st.session_state.result = None

    progress_placeholder = st.empty()
    status_placeholder = st.empty()

    agent_steps = {
        "planner": ("🗂️ Planning research structure…", "🗂️ Plan complete"),
        "retriever": ("🔍 Retrieving sources (web + arXiv + RAG)…", "🔍 Sources retrieved"),
        "reranker": ("🏆 Reranking by relevance…", "🏆 Reranking done"),
        "critic": ("🧐 Evaluating source quality…", "🧐 Quality validated"),
        "writer": ("✍️ Writing report with citations…", "✍️ Report generated"),
    }

    progress_placeholder.markdown(
        '<div class="card card-accent">'
        '<p style="color:#f5c518;margin:0;font-weight:600;">🚀 Research pipeline starting…</p>'
        '</div>',
        unsafe_allow_html=True
    )

    try:
        from app.config.settings import get_settings
        from app.utils.intent import is_research_query, get_direct_response
        from app.schemas.state import ResearchState

        settings = get_settings()
        t_intent = time.perf_counter()
        is_research = True if force_research else is_research_query(
            query=query,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.llm_model,
        )
        intent_ms = (time.perf_counter() - t_intent) * 1000

        if not is_research:
            t0 = time.perf_counter()
            reply = get_direct_response(
                query=query,
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                model=settings.llm_model,
            )
            total_ms = (time.perf_counter() - t0) * 1000

            progress_placeholder.markdown(
                '<div class="card card-accent">'
                '<p style="color:#4caf77;margin:0;font-weight:600;">💬 Casual message detected — replied directly without research pipeline.</p>'
                '</div>',
                unsafe_allow_html=True,
            )

            st.session_state.result = ResearchState(
                user_query=query,
                final_report=reply,
                iteration_count=0,
                verified_docs=[],
                latency_ms={"intent": total_ms, "total": total_ms},
                agent_logs=[
                    {
                        "agent": "intent",
                        "classification": "casual",
                        "pipeline_skipped": True,
                        "elapsed_ms": total_ms,
                    }
                ],
            )
            st.session_state.history.append(query)
            st.session_state.running = False
            st.rerun()

        graph, memory = load_pipeline()

        # Monkey-patch to show live agent steps
        step_html_parts = []

        def show_steps(active_key: str):
            html = ""
            for key, (working, done) in agent_steps.items():
                if key == active_key:
                    html += f'<div class="agent-step step-active">⏳ {working}</div>'
                elif list(agent_steps.keys()).index(key) < list(agent_steps.keys()).index(active_key):
                    html += f'<div class="agent-step step-done">✓ {done}</div>'
                else:
                    html += f'<div class="agent-step step-pending">○ {done}</div>'
            progress_placeholder.markdown(
                f'<div class="card">{html}</div>',
                unsafe_allow_html=True
            )

        from app.graph.research_graph import run_research

        # Run with progress updates
        show_steps("planner")
        time.sleep(0.3)

        # Get agents from pipeline internals
        compiled_graph = graph

        # Run via graph (shows agent steps via timing approximation)
        import asyncio
        import threading

        result_container = {}

        def run_in_thread():
            try:
                result = run_research(
                    query=query,
                    compiled_graph=compiled_graph,
                    memory=memory,
                    max_iterations=max_iter,
                )
                result_container["result"] = result
            except Exception as e:
                result_container["error"] = str(e)

        # Simulate progressive status while running
        thread = threading.Thread(target=run_in_thread)
        thread.start()

        step_keys = list(agent_steps.keys())
        step_idx = 0
        show_steps(step_keys[0])

        while thread.is_alive():
            # Rotate steps every ~4 seconds for visual feedback
            new_idx = min(int((time.time() % 20) / 4), len(step_keys) - 1)
            if new_idx != step_idx:
                step_idx = new_idx
                show_steps(step_keys[step_idx])
            time.sleep(0.5)

        thread.join()

        if "error" in result_container:
            raise RuntimeError(result_container["error"])

        result = result_container["result"]
        result.latency_ms["intent"] = intent_ms
        result.agent_logs.insert(0, {
            "agent": "intent",
            "classification": "research" if is_research else "casual",
            "pipeline_skipped": False,
            "elapsed_ms": intent_ms,
        })

        # Show all done
        done_html = "".join(
            f'<div class="agent-step step-done">✓ {done}</div>'
            for _, (_, done) in agent_steps.items()
        )
        progress_placeholder.markdown(
            f'<div class="card">{done_html}</div>',
            unsafe_allow_html=True
        )

        st.session_state.result = result
        st.session_state.history.append(query)
        st.session_state.running = False

    except Exception as e:
        progress_placeholder.error(f"Pipeline error: {e}")
        st.session_state.running = False


# ─── Results Display ─────────────────────────────────────────────────────────

result = st.session_state.result

if result:
    st.markdown("---")

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(
            f'<div class="metric-box">'
            f'<div class="metric-value">{result.iteration_count}</div>'
            f'<div class="metric-label">Iterations</div></div>',
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f'<div class="metric-box">'
            f'<div class="metric-value">{len(result.verified_docs)}</div>'
            f'<div class="metric-label">Sources Used</div></div>',
            unsafe_allow_html=True
        )
    with col3:
        total_ms = result.latency_ms.get("total", 0)
        st.markdown(
            f'<div class="metric-box">'
            f'<div class="metric-value">{total_ms/1000:.1f}s</div>'
            f'<div class="metric-label">Total Time</div></div>',
            unsafe_allow_html=True
        )
    with col4:
        tokens = result.token_usage.get("total", 0)
        st.markdown(
            f'<div class="metric-box">'
            f'<div class="metric-value">{tokens:,}</div>'
            f'<div class="metric-label">Tokens</div></div>',
            unsafe_allow_html=True
        )

    st.markdown("---")

    # Tabs
    tab_report, tab_plan, tab_sources, tab_logs = st.tabs([
        "📄 Report", "🗂️ Research Plan", "📚 Sources", "🔍 Agent Logs"
    ])

    with tab_report:
        st.markdown(
            f'<div class="report-container">{result.final_report}</div>',
            unsafe_allow_html=True
        )
        
        st.download_button(
            "⬇️ Download Report (MD)",
            data=result.final_report,
            file_name="research_report.md",
            mime="text/markdown",
        )

    with tab_plan:
        if result.research_plan:
            plan = result.research_plan
            st.markdown(f"### {plan.title}")
            st.markdown(f"**Objective:** {plan.objective}")
            
            col_sq, col_kt = st.columns(2)
            with col_sq:
                st.markdown("**Sub-queries:**")
                for q in plan.sub_queries:
                    st.markdown(f"- {q}")
            with col_kt:
                st.markdown("**Key Themes:**")
                for t in plan.key_themes:
                    st.markdown(f"- {t}")
            
            st.markdown("**Expected Sections:**")
            for s in plan.expected_sections:
                st.markdown(f"- {s}")

    with tab_sources:
        docs = result.verified_docs
        if docs:
            for i, doc in enumerate(docs, 1):
                badge_cls = (
                    "badge-arxiv" if doc.source == "arxiv"
                    else "badge-memory" if doc.source == "memory"
                    else "badge-web"
                )
                with st.expander(f"[{i}] {doc.title or doc.url or 'Source'}", expanded=False):
                    st.markdown(
                        f'<span class="source-badge {badge_cls}">{doc.source}</span>'
                        f'<span style="color:#6b7280;font-size:0.8rem;">Credibility: {doc.credibility_score:.0%} | Score: {doc.score:.3f}</span>',
                        unsafe_allow_html=True,
                    )
                    if doc.url:
                        st.markdown(f"🔗 [{doc.url}]({doc.url})")
                    st.markdown(doc.content[:600] + ("…" if len(doc.content) > 600 else ""))
        else:
            st.info("No verified sources available.")

    with tab_logs:
        st.markdown("**Latency breakdown:**")
        latency_data = {k: f"{v:.0f}ms" for k, v in result.latency_ms.items()}
        st.json(latency_data)
        
        st.markdown("**Agent execution logs:**")
        for log_entry in result.agent_logs:
            agent_name = log_entry.get("agent", "unknown")
            with st.expander(f"🤖 {agent_name.title()} Agent", expanded=False):
                st.json(log_entry)

elif not st.session_state.running and not result:
    # Placeholder state
    st.markdown("""
    <div class="card" style="text-align:center;padding:3rem;">
      <p style="font-size:3rem;margin:0;">🔬</p>
      <p style="color:#8892a4;font-size:1.1rem;margin-top:0.5rem;">
        Enter a research query above and click <strong style="color:#f5c518;">Research →</strong>
      </p>
      <p style="color:#4a5568;font-size:0.85rem;">
        The system will plan, retrieve, validate, and generate a citation-grounded report
      </p>
    </div>
    """, unsafe_allow_html=True)
