"""
AI Law Agent — Streamlit Application
Constitution of Pakistan Q&A powered by LangChain + Groq + ChromaDB
"""

# ── sqlite3 patch for ChromaDB ────────────────────────────────────────────────
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Law Agent — Pakistan Constitution",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
_ROOT        = Path(__file__).parent
PDF_PATH     = _ROOT / "data" / "constitution.pdf"
CHROMA_DIR   = str(_ROOT / "chroma_db")
COLLECTION   = "pakistan_constitution"

GROQ_API_KEY   = os.getenv("GROQ_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

if TAVILY_API_KEY:
    os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

EXAMPLE_QUERIES = [
    ("Fundamental Rights",    "What are the fundamental rights guaranteed by the Constitution of Pakistan?"),
    ("Article 10A",           "What does Article 10A say about the right to a fair trial?"),
    ("Freedom of Speech",     "Explain the freedom of speech provisions and find any recent court cases about it."),
    ("President Removal",     "What is the procedure for removal or impeachment of the President under the Constitution?"),
    ("Interest Calculation",  "If a fine is PKR 50,000 and 12% annual interest applies, what is the total amount owed after 2 years?"),
]

SAMPLE_DOCUMENT = """\
RENTAL AGREEMENT

This Rental Agreement is entered into on 1st January 2024 between:
Landlord: Mr. Ahmed Khan, House No. 15, Block B, Gulberg III, Lahore.
Tenant:   Ms. Sara Ali, CNIC No. 35202-1234567-8.

1. The Landlord agrees to rent Flat No. 302, Green Tower, Gulberg II, Lahore.
2. Monthly rent: PKR 45,000, payable on or before the 5th of each month.
3. Security deposit: PKR 90,000 (two months rent), refundable on vacating.
4. Agreement period: 12 months — 1st January 2024 to 31st December 2024.
5. Either party may terminate with 30 days written notice.
6. Late payment attracts a penalty of 2% per month.
7. Disputes subject to the jurisdiction of courts in Lahore under the laws of Pakistan.
"""

TOOL_INFO = [
    ("🔍", "constitution_search",     "Semantic RAG search over the Constitution PDF"),
    ("📄", "legal_document_analyzer", "Extracts clauses, dates, and parties from documents"),
    ("🌐", "tavily_search",           "Live web search for recent judgments & amendments"),
    ("🧮", "calculator",              "Computes fines, interest, rent totals, timelines"),
]


# ── ChromaDB helpers ──────────────────────────────────────────────────────────
def _get_chunk_count() -> int:
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        return client.get_or_create_collection(COLLECTION).count()
    except Exception:
        return 0


# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("messages",     []),
    ("tool_steps",   []),    # list[list[(action, observation)]]
    ("agent",        None),
    ("pending_q",    None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Agent loader ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI Law Agent…")
def load_agent(api_key: str):
    from agent.law_agent import create_law_agent
    return create_law_agent(api_key)


if GROQ_API_KEY and st.session_state.agent is None:
    st.session_state.agent = load_agent(GROQ_API_KEY)


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("⚖️ AI Law Agent")
    st.caption("Constitution of Pakistan — Q&A")
    st.divider()

    # ── API Status ────────────────────────────────────────────────────────────
    st.subheader("🔑 API Status")
    if GROQ_API_KEY:
        st.success("✅ Groq API key loaded")
    else:
        st.error("❌ GROQ_API_KEY missing — add to .env")

    if TAVILY_API_KEY:
        st.success("✅ Tavily API key loaded")
    else:
        st.warning("⚠️ TAVILY_API_KEY missing — web search off")

    st.divider()

    # ── Knowledge Base / Index Button ─────────────────────────────────────────
    st.subheader("📚 Knowledge Base")
    chunk_count = _get_chunk_count()

    if chunk_count > 0:
        st.success(f"✅ Constitution indexed ({chunk_count:,} chunks)")
        btn_label = "🔄 Re-index Constitution"
        btn_type  = "secondary"
    else:
        st.warning("⚠️ Not indexed yet — click below to index")
        btn_label = "📖 Index Constitution"
        btn_type  = "primary"

    if not PDF_PATH.exists():
        st.info("constitution.pdf not found in data/ folder.")
    else:
        if st.button(btn_label, use_container_width=True, type=btn_type):
            from indexer import index_constitution
            status_box = st.empty()
            msgs: list[str] = []

            def _cb(m: str):
                msgs.append(m)
                status_box.info("\n".join(msgs[-4:]))

            with st.spinner("Indexing — this may take 1–2 minutes…"):
                n, err = index_constitution(str(PDF_PATH), progress_callback=_cb)

            status_box.empty()
            if err:
                st.error(f"❌ {err}")
            else:
                st.success(f"✅ Indexed {n:,} chunks!")
                st.rerun()

    st.divider()

    # ── Tools Info ────────────────────────────────────────────────────────────
    st.subheader("🔧 Available Tools")
    for icon, name, desc in TOOL_INFO:
        st.markdown(f"**{icon} `{name}`**  \n{desc}")
        st.write("")

    st.divider()

    # ── Document Upload ───────────────────────────────────────────────────────
    st.subheader("📂 Analyze a Document")
    uploaded = st.file_uploader(
        "Upload a .txt legal document",
        type=["txt"],
        label_visibility="collapsed",
    )
    if uploaded:
        doc_text = uploaded.read().decode("utf-8", errors="ignore")
        if st.button("🔍 Analyze Uploaded Document", use_container_width=True):
            st.session_state.pending_q = (
                f"Please analyze this legal document:\n\n{doc_text}"
            )
            st.rerun()

    if st.button("📋 Use Sample Rental Agreement", use_container_width=True):
        st.session_state.pending_q = (
            f"Please analyze this legal document:\n\n{SAMPLE_DOCUMENT}"
        )
        st.rerun()

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages   = []
        st.session_state.tool_steps = []
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════
st.title("⚖️ AI Law Agent")
st.caption(
    "Ask questions about the **Constitution of the Islamic Republic of Pakistan** "
    "• Powered by LangChain + Groq + ChromaDB"
)

if not GROQ_API_KEY:
    st.error("🔑 Add GROQ_API_KEY to your .env file to get started.")
    st.stop()

if chunk_count == 0:
    st.warning(
        "📚 The Constitution has not been indexed yet. "
        "Click **'Index Constitution'** in the sidebar — it only takes about a minute."
    )

st.divider()

# ── Example query buttons ─────────────────────────────────────────────────────
st.subheader("💡 Try These Queries")
cols = st.columns(len(EXAMPLE_QUERIES))
for col, (label, query) in zip(cols, EXAMPLE_QUERIES):
    if col.button(label, use_container_width=True):
        st.session_state.pending_q = query

st.divider()

# ── Two-column layout: Chat | Tool Calls ──────────────────────────────────────
chat_col, tools_col = st.columns([3, 2])

# ── Chat column ───────────────────────────────────────────────────────────────
with chat_col:
    st.subheader("💬 Chat")

    # Render history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input (chat box or pending query from sidebar/buttons)
    user_input = st.chat_input("Ask a legal question about the Constitution of Pakistan…")

    if st.session_state.pending_q:
        user_input = st.session_state.pending_q
        st.session_state.pending_q = None

    if user_input:
        if st.session_state.agent is None:
            st.error("Agent is not loaded. Check GROQ_API_KEY.")
            st.stop()

        # Show user message
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Build chat history for multi-turn memory
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        history = []
        for m in st.session_state.messages[:-1]:
            if m["role"] == "user":
                history.append(HumanMessage(content=m["content"]))
            else:
                history.append(AIMessage(content=m["content"]))

        # Run the agent
        with st.chat_message("assistant"):
            with st.spinner("⚖️ Agent is thinking…"):
                try:
                    result = st.session_state.agent.invoke({
                        "messages": [*history, HumanMessage(content=user_input)],
                    })

                    answer_message = next(
                        (
                            message
                            for message in reversed(result["messages"])
                            if isinstance(message, AIMessage)
                            and not message.tool_calls
                        ),
                        None,
                    )
                    if answer_message is None:
                        raise RuntimeError("The agent returned no final answer.")
                    answer = answer_message.content
                    if isinstance(answer, list):
                        answer = "".join(
                            block if isinstance(block, str)
                            else block.get("text", "")
                            for block in answer
                            if isinstance(block, (str, dict))
                        )

                    tool_calls = {}
                    steps = []
                    for message in result["messages"]:
                        for tool_call in getattr(message, "tool_calls", []):
                            tool_calls[tool_call["id"]] = tool_call
                        if isinstance(message, ToolMessage):
                            tool_call = tool_calls.pop(
                                message.tool_call_id,
                                {
                                    "name": message.name or "unknown tool",
                                    "args": {},
                                },
                            )
                            steps.append((
                                tool_call["name"],
                                tool_call["args"],
                                message.content,
                            ))
                except Exception as exc:
                    answer = f"❌ Agent error: {exc}"
                    steps  = []

            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.tool_steps.append(steps)
        st.rerun()


# ── Tool Calls column ─────────────────────────────────────────────────────────
with tools_col:
    st.subheader("🔧 Agent Tool Calls")

    TOOL_ICONS = {
        "constitution_search":     "🔍",
        "legal_document_analyzer": "📄",
        "tavily_search":           "🌐",
        "calculator":              "🧮",
    }

    if not st.session_state.tool_steps:
        st.info("Ask a question to see which tools the agent uses and what it found.")
    else:
        last_steps = st.session_state.tool_steps[-1]

        if not last_steps:
            st.info("The agent answered the last question without calling any tools.")
        else:
            st.caption(
                f"**{len(last_steps)} tool call(s)** used for the last response:"
            )
            for i, (tool_name, tool_input, observation) in enumerate(last_steps, start=1):
                icon = TOOL_ICONS.get(tool_name, "🔧")

                with st.expander(
                    f"{icon} **{i}. {tool_name}**", expanded=(i == 1)
                ):
                    st.caption("**Input sent to tool:**")
                    if isinstance(tool_input, dict):
                        for k, v in tool_input.items():
                            st.code(f"{k}: {str(v)[:400]}", language="text")
                    else:
                        st.code(str(tool_input)[:400], language="text")

                    st.caption("**Tool output (excerpt):**")
                    obs = str(observation)
                    st.markdown(obs[:600] + ("…" if len(obs) > 600 else ""))

        # History of all turns
        if len(st.session_state.tool_steps) > 1:
            with st.expander("📋 Tool call history (all turns)"):
                for turn, steps in enumerate(st.session_state.tool_steps, start=1):
                    if steps:
                        tools_used = ", ".join(
                            f"{TOOL_ICONS.get(s[0], '🔧')} {s[0]}"
                            for s in steps
                        )
                        st.write(f"**Turn {turn}:** {tools_used}")
                    else:
                        st.write(f"**Turn {turn}:** no tools called")
