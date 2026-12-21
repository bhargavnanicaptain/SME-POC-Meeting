# Meetwise — AI Meeting-to-Action Assistant

A full-stack POC that turns meeting transcripts into structured summaries, decisions, action items, owners, deadlines, open questions, and risks using Google Gemini.

## Project structure

```text
meeting-poc/
├── backend/
│   ├── app/main.py
│   ├── .env.example
│   ├── requirements.txt
│   └── .gitignore
└── frontend/
    ├── src/App.tsx
    ├── src/main.tsx
    ├── src/style.css
    ├── .env.example
    ├── package.json
    └── vite.config.ts
```

## Prerequisites
- Python 3.11 or newer (Python 3.13 recommended)
- Node.js 20 or newer and npm
- A Google Gemini API key

## Run the backend (Windows PowerShell)

```powershell
cd meeting-poc\backend
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend/.env` and set `GEMINI_API_KEY` to your own key. Keep the key private and do not commit `.env`.

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Backend docs: http://127.0.0.1:8000/docs

## Run the frontend (second terminal)

```powershell
cd meeting-poc\frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Open http://localhost:5173.

## Features
- Paste meeting notes or upload PDF, DOCX, or TXT transcripts
- Gemini-powered structured meeting analysis
- Summary, decisions, action items, owners, deadlines, open questions, and risks
- Update action item status (Open / In Progress / Done)
- Persist meeting analyses in SQLite
- Browse, search, reopen, and delete meeting history
- Health/configuration page

## API endpoints
- `GET /api/health`
- `POST /api/meetings/analyse` (multipart form: `title`, `transcript`, optional `file`)
- `GET /api/meetings`
- `GET /api/meetings/{meeting_id}`
- `PATCH /api/meetings/{meeting_id}/actions/{action_index}`
- `DELETE /api/meetings/{meeting_id}`

## Deployment notes
Deploy the frontend to Vercel with `VITE_API_BASE_URL` set to the public backend URL. Deploy the backend to a Python-compatible host with `GEMINI_API_KEY`, `GEMINI_MODEL`, `DATABASE_PATH`, and `CORS_ORIGINS` environment variables. For production, use persistent storage for SQLite or migrate to a managed database; do not rely on ephemeral container disk. Restrict CORS to the deployed Vercel domain.

## Important limitations
- PDF files that contain only scanned images need OCR; this POC currently extracts selectable PDF text.
- Relative dates are intentionally preserved as spoken instead of guessed.
- The analysis endpoint sends up to 50,000 transcript characters to Gemini.
- This is a demonstration POC, not a compliance-certified meeting recorder or transcription service.
