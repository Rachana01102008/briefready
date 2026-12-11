# BriefReady

**BriefReady** is a scope-auditing tool with a Web UI and REST API that turns vague client requests into clear, editable project briefs without inventing assumptions.

- **Live Web App:** https://briefready-8lkv.onrender.com/ *(first load after idle may take ~30s to wake up)*
- **Built for:** CodeEncoders India 2026 by **Team Hack Grid**

---

## How It Works
- **Zero-Hallucination Audit:** Separates raw client messages into **Confirmed** requirements, **Unclear** wording (with risk explanations), and **Missing** decisions marked **`To be confirmed`**.
- **Deterministic Quote Guardrail:** Verifies in Python that every `Confirmed` and `Unclear` quote exists verbatim in the input text; any unverified AI claim is automatically downgraded to `To be confirmed`.
- **Editable Split-Pane Workspace:** Inline source-quote highlights on the left paired with an editable **Draft Brief**, **Deliverables Checklist**, and **Client Questions** on the right (persisted locally via `localStorage`).

## Tech Stack
- **Backend & AI:** Python, FastAPI, Pydantic, Google Gemini API (`gemini-3.5-flash-lite`)
- **Frontend:** HTML5, Tailwind CSS, Vanilla JS (served directly by FastAPI)
- **Deployment:** Render & GitHub

## Run Locally
bash
git clone [https://github.com/vineetinamdarr/briefready.git](https://github.com/vineetinamdarr/briefready.git)
cd briefready
pip install -r requirements.txt
echo GEMINI_API_KEY=your_api_key_here > .env
uvicorn main:app --reload --port 8000
Once running, open:

* **Web Interface:** `http://localhost:8000`
* **Interactive API Docs (Swagger UI):** `http://localhost:8000/docs`



## Using the Split-Pane UI

1. **Paste or Pick a Sample:** Paste any raw client message (up to 10,000 characters) or click one of the built-in sample presets (*Vague bakery site*, *Mostly clear studio site*, *Dog-walker app*).
2. **Audit Request:** Click **Audit this request** (`Ctrl + Enter`).
3. **Trace Source Quotes:** The left pane highlights **Confirmed** phrases in green and **Unclear** phrases in amber; clicking any highlight jumps directly to its corresponding audit card on the right.
4. **Edit & Export:** Switch across **Review**, **Draft brief**, **Checklist**, and **Client questions** to edit fields inline, add custom tasks/questions, and copy formatted outputs in one click.

---

## Contributing & QA Guidelines

`main` is branch-protected to keep the live Render deployment stable:

1. Create a feature branch from `main` (`git checkout -b feature/<topic>`).
2. Make your code, documentation, or QA log changes (`qa_log.md`).
3. Push your branch and open a Pull Request against `main` for review.

---

## Support & License

* **Support:** For bugs, suggestions, or hackathon feedback, open an issue or discussion in the [GitHub repository](https://github.com/vineetinamdarr/briefready).
* **License:** Distributed under the **Apache-2.0 License**. All pasted project requests are processed transiently and stored only locally in the user's browser (`localStorage`).

---

## Team Hack Grid

Built for **CodeEncoders India 2026 (WeCodeCoders)** by **Team Hack Grid**:

* **Vineet Inamdar** — Backend & AI Pipeline (FastAPI, Pydantic schemas, Gemini structured extraction, quote-verification guardrail, Render deployment)
* **Ritvik K** — Frontend Core & UI (Split-pane workspace, source-quote highlighter, editable brief, interactive checklist, copy/export)
* **Rachana T** — Product & QA (Edge-case test suite, usability testing, structured feedback logging)
* **Vaishalini M N** — Product, QA & Documentation (End-to-end validation, responsible-design review, submission decks, documentation)
