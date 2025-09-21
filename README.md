# Meesho Tech Track — Prepaid Uplift Demo

See backend/ for code. Run:

\\\powershell
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
uvicorn meesho_prepaid_uplift_monolith:app --host 0.0.0.0 --port 8000 --reload
\\\

Open: http://localhost:8000/ui?autoplay=1&kiosk=1
Docs:  http://localhost:8000/docs
