import os
import time

import streamlit as st

import ui
from core import chatbot, llm, proof

MAX_AI_CALLS = 30       # per browser session
SUGGESTED = ["What should I purchase today?", "Show my biggest business risks.", "Which customers should I contact?",
             "Will I face a cash shortage?", "Explain my demand forecast.", "Ente business-il cash shortage varumo?",
             "ഞാൻ ഇന്ന് എന്ത് വാങ്ങണം?", "What happens if sales increase by 20%?",
             "Which products are at risk of expiry?", "Enikku innu entha vaangendathu?"]
WELCOME = """**Welcome to GallaAI Assistant.** Your intelligent business partner. Ask me about inventory, demand forecasting, customer payments and cash flow.

You can type in English, Manglish or മലയാളം."""


@st.cache_data(show_spinner=False)
def replay():
    return proof.simulate(ui.dataset())


def configuration():
    names = ("GALLAAI_PROVIDER", "GALLAAI_API_KEY", "GALLAAI_MODEL", "GALLAAI_BASE_URL")
    try:
        secrets = {n: st.secrets[n] for n in names if n in st.secrets}
    except Exception:       # no secrets.toml file
        secrets = {}
    return llm.load_config(secrets, os.environ)


services = chatbot.Services(ui.dataset, ui.baseline, ui.run, ui.customer_table, replay)
state = st.session_state
state.setdefault("chat", [])
state.setdefault("chat_context", None)
state.setdefault("ai_calls", 0)
state.setdefault("ai_cache", {})


def clear():
    state.chat, state.chat_context = [], None


def ask(question):
    state.pending = question


ui.header("GallaAI Assistant", "Ask about your business in English, മലയാളം or Manglish", ask=False)
config, reason = configuration()
left, right = st.columns([4, 1], vertical_alignment="center")
with left:
    if config is None:
        st.info(f"**Built-in mode.** {reason} Answers come from GallaAI's own rules, which understand common "
                "questions only. See README.md to connect an AI provider.")
    else:
        st.caption(f"AI provider configured: {config.provider} · {config.model}. Your question and the retrieved "
                   "business figures are sent to this provider.")
with right:
    st.button("Clear conversation", icon=":material/delete:", on_click=clear, width="stretch")

with st.chat_message("assistant", avatar=":material/insights:"):
    st.markdown(WELCOME)
if not state.chat:
    st.markdown("**Suggested business questions**")
    columns = st.columns(2)
    for i, text in enumerate(SUGGESTED):
        columns[i % 2].button(text, key=f"q{i}", on_click=ask, args=(text,), width="stretch")


def show(message):
    avatar = ":material/insights:" if message["role"] == "assistant" else ":material/person:"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message.get("notice"):
            st.warning(message["notice"])
        if message["role"] == "assistant":
            tag = "AI-worded from GallaAI data" if message["source"] == "ai" else "Built-in answer"
            st.caption(f"{tag} · Sources: {', '.join(message['modules']) or 'none'} · simulated data")
            if message["facts"] and message["source"] == "ai":
                with st.expander("Check the figures used"):
                    st.markdown(message["facts"])


for message in state.chat:
    show(message)

typed = st.chat_input("Ask about stock, demand, customers or cash...", max_chars=chatbot.MAX_QUESTION)
question = typed or state.pop("pending", None)
if question and question.strip():
    user = {"role": "user", "content": question.strip()}
    history = list(state.chat)
    state.chat.append(user)
    show(user)
    previous = state.chat_context
    cache_key = (user["content"].lower(), str(previous), str(config and (config.provider, config.model)))
    with st.spinner("Checking your business data..."):
        if cache_key in state.ai_cache:          # same question again: no second API call
            reply, found = state.ai_cache[cache_key]
        else:
            active = config
            if config and (state.ai_calls >= MAX_AI_CALLS or time.time() - state.get("last_call", 0) < 2):
                active = None
            try:
                reply, found = chatbot.answer(user["content"], services, active, history, previous)
            except Exception:       # keep the page usable if something unexpected fails
                st.error("GallaAI could not answer that question. Please try again or rephrase it.")
                st.stop()
            if active:
                state.ai_calls += 1
                state.last_call = time.time()
                if reply.source == "ai":
                    state.ai_cache[cache_key] = (reply, found)
            elif config:
                reply.notice = "AI call limit reached or asked too quickly; this is the built-in answer."
    state.chat_context = found
    state.chat.append({"role": "assistant", "content": reply.text, "source": reply.source,
                       "modules": reply.modules, "facts": reply.facts, "notice": reply.notice})
    st.rerun()
