"""Streamlit UI for the study agent.   Run:  uv run streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

from study_agent import config
from study_agent.agent import StudyAgent
from study_agent.llm import LLM
from study_agent.tools import Toolbox

st.set_page_config(page_title="AI Academy Study Agent", page_icon="🎓", layout="wide")

EXAMPLES = {
    "Compare + recommend": "Compare ChromaDB, Qdrant and Milvus. Which one fits a project with 5 million vectors?",
    "Revision notes": "Make revision notes on the three chunking strategies and save them as a file.",
    "Quiz me": "Create a 5-question quiz with answers on GraphRAG and agentic RAG, and save it.",
    "Quote the speaker": "What exactly did the speaker say about PostgreSQL as a vector database?",
    "Study plan": "What does the course cover? Suggest a 3-step study plan.",
    "LinkedIn post": "Write a LinkedIn post (5-7 sentences) about yourself: what you do, how you were built, "
                     "and that you were created as part of the Ciklum AI Academy. Mention @Ciklum.",
}


@st.cache_resource
def get_toolbox() -> Toolbox:
    return Toolbox()


toolbox = get_toolbox()

with st.sidebar:
    st.header("⚙️ Agent settings")
    model = st.text_input("LLM (Ollama)", config.LLM_MODEL, help="e.g. qwen2.5:3b (fast) or qwen2.5:7b (better)")
    reflect = st.toggle("Self-reflection", value=True, help="Off = answer the first draft without self-review")
    max_revisions = st.slider("Max revisions", 0, 2, config.MAX_REVISIONS)
    st.caption(f"Knowledge base: {toolbox.retriever.store.count()} chunks · embeddings {config.EMBED_MODEL}")
    st.caption("Answers take 1–4 minutes on a laptop CPU: every step is a local LLM call.")

st.title("🎓 AI Academy Study Agent")
st.caption("Plans, searches the lecture slides and recordings, drafts an answer, reviews its own work "
           "and revises it, all locally.")

if toolbox.retriever.store.count() == 0:
    st.error("The knowledge base is empty. Run `uv run python -m study_agent.ingest` first.")
    st.stop()

tab_agent, tab_files, tab_runs = st.tabs(["🤖 Agent", "📁 Study files", "📈 Run history"])

with tab_agent:
    cols = st.columns(len(EXAMPLES))
    for col, (label, text) in zip(cols, EXAMPLES.items()):
        if col.button(label, width="stretch"):
            st.session_state.task = text
    task = st.text_area("Your task", key="task", height=80,
                        placeholder="e.g. Explain hybrid search and quiz me on it")
    go = st.button("Run agent", type="primary", disabled=not task.strip())

    if go:
        trace_box = st.status("Agent working…", expanded=True)

        def on_event(kind: str, e: dict) -> None:
            with trace_box:
                if kind == "plan":
                    st.markdown("**🧭 Plan**\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(e["steps"], 1)))
                elif kind == "tool_call":
                    args = ", ".join(f"{k}=`{v}`" for k, v in e["arguments"].items()
                                     if k != "content") or "no arguments"
                    st.markdown(f"🔧 `{e['tool']}` ({args}) · {e['t']:.0f}s")
                elif kind == "tool_result":
                    with st.expander(f"📄 result of {e['tool']}"):
                        st.text(e["result"][:3000])
                elif kind == "draft":
                    with st.expander(f"✍️ Draft {e['attempt']} ({len(e['text'].split())} words) · {e['t']:.0f}s"):
                        st.markdown(e["text"])
                elif kind == "reflection":
                    icon = "✅" if e["passed"] else "⚠️"
                    st.markdown(f"🪞 **Self-review of draft {e['attempt']}: {e['score']}/5** {icon}")
                    for p in e["problems"]:
                        st.markdown(f"&nbsp;&nbsp;&nbsp;– {p}")
                elif kind == "revise":
                    st.markdown(f"🔁 **Revising** (attempt {e['attempt']})")
                trace_box.update(label=f"Agent working… ({e['t']:.0f}s)")

        agent = StudyAgent(llm=LLM(model), toolbox=toolbox, reflect=reflect, max_revisions=max_revisions,
                           on_event=on_event)
        result = agent.run(task)
        trace_box.update(label=f"Done in {result.metrics['seconds']:.0f}s", state="complete", expanded=False)
        st.session_state.last = result

    result = st.session_state.get("last")
    if result:
        st.markdown("### Answer")
        st.markdown(result.answer)
        if result.evidence:
            with st.expander(f"📚 Sources cited ({len(result.evidence)})"):
                for ev in result.evidence:
                    st.markdown(f"**[{ev['id']}] {ev['label']}**")
                    st.text(ev["text"][:1200])
        m = result.metrics
        c = st.columns(5)
        c[0].metric("Time", f"{m['seconds']:.0f}s")
        c[1].metric("LLM calls", m["llm_calls"])
        c[2].metric("Tool calls", m["tool_calls"])
        c[3].metric("Self-review", f"{m['final_score']}/5" if m["final_score"] else "off",
                    delta=(m["final_score"] - m["first_score"]) if m["revised"] else None)
        c[4].metric("Revisions", m["attempts"] - 1)
        st.info(f"🪞 **Self-assessment:** {result.self_assessment}")

with tab_files:
    files = sorted(config.NOTES_DIR.glob("*.md")) if config.NOTES_DIR.exists() else []
    if not files:
        st.info("No study files yet. Ask the agent to make notes or a quiz and save them.")
    for f in files:
        with st.expander(f"📄 {f.name}"):
            content = f.read_text(encoding="utf-8")
            st.markdown(content)
            st.download_button("Download", content, file_name=f.name, key=f"dl-{f.name}")

with tab_runs:
    if not config.RUNS_FILE.exists():
        st.info("No runs yet.")
    else:
        runs = [json.loads(line) for line in config.RUNS_FILE.read_text(encoding="utf-8").splitlines() if line]
        df = pd.DataFrame(runs)[["time", "task", "model", "reflection", "seconds", "tool_calls", "llm_calls",
                                  "first_score", "final_score", "revised", "self_assessment"]]
        st.dataframe(df.iloc[::-1], hide_index=True, width="stretch")
