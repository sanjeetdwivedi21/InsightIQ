# Deploying InsightIQ on Streamlit Community Cloud

This app is a Streamlit app, so it needs a server that keeps a Python process running (not a serverless host such as Vercel).
Streamlit Community Cloud runs it straight from a GitHub repository.

## Before you deploy (checklist)

1. `python -m pytest tests -q` passes on your machine.
2. `git status` shows no `.env` and no `*.zip`; `.gitignore` is committed.
3. Any API key that was ever pasted into a chat, an issue or a screenshot has been **revoked** and replaced.
4. `requirements.txt` is committed (it lists only what the app imports; `requirements-dev.txt` is for tests).
5. The repository is pushed to GitHub (public, or private if your Community Cloud plan allows it).

## Deploy

1. Go to <https://share.streamlit.io> and sign in with GitHub, then **Create app** and pick this repository.
2. Branch: `main`. Main file path: `app.py`.
3. Open **Advanced settings**:
   - **Python version:** choose a recent version offered there. The app was developed on Python 3.14, so check the version you pick
     with a first deploy before relying on it.
   - **Secrets:** paste the following (TOML, top-level keys). Community Cloud also exposes top-level secrets as environment
     variables, which is how the app reads its settings. Put your own key in; never commit this block.

```toml
LLM_PROVIDER = "nvidia"
LLM_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
LLM_THINKING = "off"
LLM_CACHE = "on"
LLM_TIMEOUT_SECONDS = "120"
MAX_QUESTIONS_PER_SESSION = "20"
NVIDIA_API_KEY = "paste-your-own-key-here"
```

4. Click **Deploy**. The first start builds the synthetic database automatically (a few seconds); later starts reuse it.

## What to expect on a hosted app

- **Storage is temporary.** The question history, saved PDF reports and the answer cache live in a small database file that can
  be reset when the app restarts or is redeployed. The business data is rebuilt identically each time (fixed random seed).
- **Free hosting has limits** (memory, sleeping after inactivity). Check the current Community Cloud documentation; the limits
  change over time.
- **Protect your AI quota.** A public demo lets strangers spend your key's free quota. This app limits questions per session
  (`MAX_QUESTIONS_PER_SESSION`) and reuses already-checked answers (`LLM_CACHE=on`). For a portfolio you can also keep the app
  private and share it only with recruiters.
- **Free AI model limits.** NVIDIA's free endpoint is rate limited and models are retired from time to time (an error 410 or 404
  means the model ID needs updating in the secrets).

## After deploying, test it by hand

Open each page; ask *Why did revenue decrease in March?*; check the Answer, Charts and SQL tabs; create a PDF and open it;
open the Data Explorer and the Query History. If a page fails, open **Manage app > Logs** on Community Cloud.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
cp .env.example .env                                   # Windows: copy .env.example .env   then add your key
streamlit run app.py
```