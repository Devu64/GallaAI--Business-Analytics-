# GallaAI
Decision support for a small grocery wholesaler. **All data is simulated** (fixed seed, "today" = 29 Dec 2026).

## Run on Windows (PowerShell, Python 3.11+)
```powershell
cd GallaAI_NEXORA_Final
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again.

## GallaAI Assistant (chatbot)
Open **GallaAI Assistant** in the sidebar. It answers in English, Malayalam or Manglish.

**Without a key** it runs in built-in mode: keyword rules understand common questions and fill fixed sentences with
GallaAI's figures. **With a key** an AI provider words the answer from the same figures.

Option A, a secrets file (run inside the project folder):
```powershell
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
notepad .streamlit\secrets.toml      # paste your key, save
streamlit run app.py
```
Option B, environment variables (current window only):
```powershell
$env:GALLAAI_PROVIDER = "gemini"       # or anthropic, openai
$env:GALLAAI_API_KEY  = "your-key"
streamlit run app.py
```
| Setting | Meaning |
|---|---|
| `GALLAAI_PROVIDER` | `gemini` (default), `anthropic`, or `openai` for any OpenAI-compatible service |
| `GALLAAI_API_KEY` | Your key. Never put it in code or share `secrets.toml` |
| `GALLAAI_MODEL` | Optional; required for `openai` |
| `GALLAAI_BASE_URL` | Optional; needed for a non-default OpenAI-compatible service |

**What is sent to the provider:** your question, the last few messages and the retrieved figures, including
(simulated) customer names. Check this before using real business data. Check the provider's pricing and limits.

**Safeguards:** a reply containing a number that is not in the retrieved figures is replaced by the built-in answer.
This does not catch a correct number attached to the wrong item, or numbers written as words.
Limits: 30 AI calls per browser session, at least 2 seconds apart, repeated questions reuse the answer.

## Hackathon demo (Scenario Simulator page)
1. Card 1: set sales growth to 20%. Show additional inventory, purchase cash and extra funding needed.
2. Card 2: set payment delay to 15 days. Show the cash line crossing zero and the collection priorities.
3. Card 4: raise the budget to about ₹64.8 L. Show the changed case quantities and lower stockout risk.
4. Card 3 (optional): set supplier cost to 5% and show margins and suggested prices.
5. Press "Reset all scenarios".

## Layout
| Path | Contents |
|---|---|
| `core/data.py` | Simulated dataset and business assumptions (cash, expenses, credit) |
| `core/forecasting.py` | XGBoost demand model and holdout test |
| `core/inventory.py` | Expiry (FEFO), stockout risk, PuLP optimiser |
| `core/cashflow.py` | 60-day cash projection |
| `core/customers.py` | Late-payment risk (logistic regression) |
| `core/scenarios.py`, `core/recommend.py` | What-if engine and advice |
| `core/chatbot.py`, `core/chat_text.py`, `core/llm.py`, `views/assistant.py` | Assistant: understanding, translations, AI provider, page |
| `core/insights.py`, `core/proof.py` | Health score, advisor, 60-day replay |
| `views/`, `ui.py`, `app.py` | Streamlit pages |

## Limits to state honestly
- Demand does not react to selling-price changes.
- Supplier price rises are costed at replacement cost, including stock already held.
- Scenarios are one at a time, not combined.
- The health score weights are a design choice, not an industry standard.
- The 60-day replay shows fewer lost sales but not higher profit than a simple reorder rule.
