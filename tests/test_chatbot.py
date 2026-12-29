import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from streamlit.testing.v1 import AppTest

from core import chatbot as C, customers, data, forecasting, llm, proof, scenarios as S
from core.chat_text import T


@pytest.fixture(scope="module")
def services():
    d = data.generate()
    bt = forecasting.backtest(d.sales)
    base = S.make_baseline(d, forecasting.Forecaster(d.sales), bt["residual_std"])
    return C.Services(lambda: d, lambda: (base, bt), lambda **k: S.run(base, **k),
                      lambda: customers.analyse(d.invoices), lambda: proof.simulate(d))


ENGLISH = {
    "Which products should I purchase today?": "buy", "Which products have low stock?": "low_stock",
    "Which products are at risk of expiry?": "expiry", "How much Matta Rice should I purchase?": "buy",
    "Why is additional stock required?": "buy", "What is the predicted demand for the next seven days?": "demand",
    "Which product has the highest demand?": "demand", "Explain the demand forecast for Coconut Oil.": "demand",
    "Which customers have high payment risk?": "customers",
    "Who should I contact first for payment collection?": "customers",
    "How much money is pending from customers?": "customers",
    "Why is Nila Bazaar considered high risk?": "customers",
    "What is my projected cash balance?": "cash", "Will my business face a cash shortage?": "cash",
    "On which day might my cash balance become negative?": "cash", "Explain my future cash-flow position.": "cash",
    "What happens if sales increase by 20%?": "scenario",
    "What happens if customers delay payments by 15 days?": "scenario",
    "What happens if supplier prices increase by 5%?": "scenario",
    "How does an increased purchasing budget affect stockout risk?": "scenario",
    "Give me a summary of my business.": "performance", "What are my biggest business risks?": "risks",
    "What should I prioritise today?": "risks", "Explain my business performance in simple language.": "performance",
    "How does GallaAI compare with traditional ordering?": "proof",
}


@pytest.mark.parametrize("question,intent", ENGLISH.items())
def test_english_questions(services, question, intent):
    reply, found = C.answer(question, services)
    assert found["intents"][0] == intent
    assert reply.language == "en" and reply.source == "rules" and reply.modules
    assert "simulated" in reply.text


@pytest.mark.parametrize("question,language,intent", [
    ("Ente business-il cash shortage varumo?", "manglish", "cash"),
    ("Innu enthu vaanganam?", "manglish", "buy"),
    ("Customers delay 15 days vaikiyal enthu sambhavikkum?", "manglish", "scenario"),
    ("ഞാൻ ഇന്ന് എന്ത് വാങ്ങണം?", "ml", "buy"),
    ("എന്റെ ബിസിനസിൽ പണക്ഷാമം വരുമോ?", "ml", "cash"),
    ("വിൽപ്പന 20% കൂടിയാൽ എന്ത് സംഭവിക്കും?", "ml", "scenario"),
])
def test_malayalam_and_manglish(services, question, language, intent):
    reply, found = C.answer(question, services)
    assert reply.language == language and found["intents"][0] == intent
    assert reply.text.endswith(f"_{T['sim'][C.LANGS.index(language)]}_")


@pytest.mark.parametrize("key", T)
def test_every_translation_uses_the_same_figures(key):
    fields = [sorted(__import__("re").findall(r"{(\w+)}", text)) for text in T[key]]
    assert fields[0] == fields[1] == fields[2]


def test_numbers_match_the_engines(services):
    base, _ = services.baseline()
    plan = services.run()["plan"]
    reply, _ = C.answer("How much Matta Rice should I purchase?", services)
    assert f"{plan.loc['Matta Rice'].buy_cases:,.0f} cases" in reply.text
    week, _ = C.answer("What is the predicted demand for the next seven days?", services)
    assert f"{base.forecast.head(7).values.sum():,.0f} units in total" in week.text
    late, _ = C.answer("What happens if customers delay payments by 15 days?", services)
    assert services.run(delay=15)["first_negative"].strftime("%d %b %Y") in late.text


@pytest.mark.parametrize("question", ["What is the weather today?", "How much Basmati Rice should I buy?",
                                      "What is my competitor charging?", "Tell me a joke"])
def test_unavailable_information(services, question):
    assert "not available" in C.answer(question, services)[0].text


def test_out_of_range_and_no_actions(services):
    assert "outside" in C.answer("What if sales increase by 90%?", services)[0].text
    assert "can't place orders" in C.answer("Place the order with the supplier", services)[0].text


def test_follow_up_keeps_context(services):
    _, first = C.answer("How much Matta Rice should I purchase?", services)
    reply, _ = C.answer("Why?", services, previous=first)
    assert reply.text.startswith("Matta Rice")


def test_broken_business_data(services):
    def broken():
        raise KeyError("sales")
    for question in ("Which customers should I contact?", "Ente cash sthithi enthanu?"):
        reply, _ = C.answer(question, replace(services, data=broken, customers=broken, run=broken))
        assert "labhyamalla" in reply.text or "unavailable" in reply.text


def test_missing_and_bad_configuration():
    cfg, why = llm.load_config({}, {})
    assert cfg is None and "GALLAAI_API_KEY" in why
    assert llm.load_config({"GALLAAI_API_KEY": "k", "GALLAAI_PROVIDER": "nope"}, {})[0] is None
    assert llm.load_config({"GALLAAI_API_KEY": "k", "GALLAAI_PROVIDER": "openai"}, {})[0] is None
    assert llm.load_config({"GALLAAI_API_KEY": "k", "GALLAAI_BASE_URL": "http://example.com"}, {})[0] is None
    assert llm.load_config({}, {"GALLAAI_API_KEY": "k"})[0].provider == "gemini"


class Fake(BaseHTTPRequestHandler):
    """Local stand-in for the providers' endpoints."""
    status, seen = 200, {}

    def do_POST(self):
        Fake.seen = {"path": self.path, "headers": dict(self.headers),
                     "body": json.loads(self.rfile.read(int(self.headers["Content-Length"])))}
        self.send_response(Fake.status)
        self.end_headers()
        if self.path.endswith("/messages"):
            out = {"content": [{"type": "text", "text": "hello from anthropic"}]}
        else:
            out = {"choices": [{"message": {"content": "hello from openai"}}]}
        self.wfile.write(json.dumps(out).encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    Fake.status = 200
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


@pytest.mark.parametrize("provider,path", [("gemini", "/chat/completions"), ("anthropic", "/messages")])
def test_request_format(server, provider, path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    cfg = llm.Config(provider, "secret", "m", server)
    assert llm.complete(cfg, "rules", [{"role": "user", "content": "hi"}]).startswith("hello")
    assert Fake.seen["path"] == path and Fake.seen["body"]["model"] == "m"
    assert "secret" in " ".join(Fake.seen["headers"].values())


def test_api_errors_fall_back_without_leaking_the_key(services, server, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    Fake.status = 429
    reply, _ = C.answer("Will I face a cash shortage?", services, llm.Config("gemini", "secret", "m", server))
    assert reply.source == "rules" and "rate limit" in reply.notice and "secret" not in reply.notice
    assert "lowest balance" in reply.text


CFG = llm.Config("gemini", "k", "m", "https://x")


def test_ai_reply_accepted_when_figures_match(services):
    def good(cfg, system, messages):
        assert "₹3.00 L" in system and messages[-1]["role"] == "user"
        return "Your lowest balance is ₹3.00 L on 05 Jan 2027 (simulated data)."
    reply, _ = C.answer("Will I face a cash shortage?", services, CFG, complete=good)
    assert reply.source == "ai"


@pytest.mark.parametrize("invented", ["You will have ₹9.99 L.", "നിങ്ങൾക്ക് ₹൯൯ ലക്ഷം", "Sales rose 47.5%"])
def test_invented_figures_are_rejected(services, invented):
    reply, _ = C.answer("Will I face a cash shortage?", services, CFG, complete=lambda *a: invented)
    assert reply.source == "rules" and "could not verify" in reply.notice


def test_assistant_page_chat_and_clear(monkeypatch):
    monkeypatch.delenv("GALLAAI_API_KEY", raising=False)
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.switch_page("views/assistant.py").run()
    assert any("Built-in mode" in i.value for i in at.info)
    next(b for b in at.button if b.label == "Will I face a cash shortage?").click().run()
    assert not at.exception and len(at.session_state["chat"]) == 2
    at.chat_input[0].set_value("Which customers should I contact?").run()
    assert len(at.session_state["chat"]) == 4 and not at.exception
    next(b for b in at.button if "Clear" in b.label).click().run()
    assert at.session_state["chat"] == []
