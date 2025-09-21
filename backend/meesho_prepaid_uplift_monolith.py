# meesho_prepaid_uplift_monolith.py
# End-to-end minimal system:
# - Synthetic data + uplift training (T-learner)
# - Offer decision with EV math
# - Address Reliability Score (sqlite-backed)
# - Payment orchestrator with PSP fallback (simulated)
# - Post-order COD→prepaid conversion window
# - Single FastAPI app, zero external deps beyond pip packages

from __future__ import annotations
import os, sqlite3, math, time, random, json, hashlib
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from joblib import dump, load
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware


DB_PATH = os.environ.get("PREPAID_DB", "prepaid.db")
MODELS_DIR = os.environ.get("MODELS_DIR", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ------------------------ Config (tune per business) ------------------------

class Config:
    # Cost/benefit assumptions used in EV math
    COD_RTO_RATE = 0.26          # typical COD RTO
    PREPAID_RTO_RATE = 0.02      # typical prepaid RTO
    RTO_COST = 70.0              # logistics+handling per RTO (₹)
    COD_FEE = 10.0               # additional COD handling per order (₹) you avoid when prepaid
    PG_FEE_RATE_DEFAULT = 0.015  # 1.5% gateway fee on prepaid
    MIN_EV_TO_SHOW = 1.0         # require at least ₹1 expected gain to show perk
    CONVERSION_WINDOW_MIN = 45   # minutes allowed for post-order conversion
    PSPS = ["upi_psp_a", "upi_psp_b", "upi_psp_c"]  # ordered fallbacks

CFG = Config()

# ------------------------ DB helpers ------------------------

def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn

def ensure_schema():
    conn = db()
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS addresses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        address_hash TEXT UNIQUE,
        pincode TEXT,
        delivered_success INTEGER DEFAULT 0,
        rto_count INTEGER DEFAULT 0,
        ndr_count INTEGER DEFAULT 0,
        last_update_ts INTEGER
    )""")
    c.execute("""
    CREATE TABLE IF NOT EXISTS orders (
        order_id TEXT PRIMARY KEY,
        user_id TEXT,
        cod INTEGER,
        basket_value REAL,
        category_id INTEGER,
        pincode TEXT,
        created_ts INTEGER,
        converted_prepaid INTEGER DEFAULT 0
    )""")
    c.execute("""
    CREATE TABLE IF NOT EXISTS payments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id TEXT,
        method TEXT,
        amount REAL,
        success INTEGER,
        psp_used TEXT,
        created_ts INTEGER
    )""")
    c.execute("""
    CREATE TABLE IF NOT EXISTS offers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        order_id TEXT,
        user_id TEXT,
        perk_code TEXT,
        perk_cost REAL,
        pg_fee_rate REAL,
        offered_ts INTEGER,
        accepted INTEGER DEFAULT 0
    )""")
    conn.commit()
    conn.close()

# ------------------------ Synthetic data & training ------------------------

def _seed_rng(seed=1337):
    np.random.seed(seed)
    random.seed(seed)

def generate_synthetic(n=20000) -> pd.DataFrame:
    _seed_rng()
    df = pd.DataFrame({
        "past_prepaid_ratio": np.clip(np.random.beta(2, 5, size=n), 0, 1),
        "user_rto_rate": np.clip(np.random.beta(2, 6, size=n)*0.6, 0, 0.6),
        "basket_value": np.random.gamma(shape=2.0, scale=300, size=n) + 100,
        "category_id": np.random.randint(0, 10, size=n),
        "pincode_rto_rate": np.clip(np.random.normal(0.18, 0.06, size=n), 0.02, 0.5),
        "device_type": np.random.choice(["android_highend","android_lowend","ios","web"], size=n, p=[0.35,0.40,0.15,0.10]),
        "hour_of_day": np.random.randint(0, 24, size=n),
        "courier_sla_days": np.random.randint(2, 7, size=n),
        "network_score": np.clip(np.random.normal(0.55, 0.25, size=n), 0, 1),
    })
    # Treatment assignment (who saw an incentive)
    df["treatment"] = np.random.binomial(1, 0.5, size=n)

    # Base log-odds for prepaid
    z = (
        -1.2
        + 2.0*df["past_prepaid_ratio"]
        - 1.5*df["user_rto_rate"]
        - 0.4*df["pincode_rto_rate"]
        + 0.0006*df["basket_value"]
        + 0.05*(df["hour_of_day"].between(20, 23).astype(int))
        + 0.2*(df["device_type"].isin(["ios","android_highend"]).astype(int))
        - 0.1*(df["courier_sla_days"])
        + 0.3*df["network_score"]
    )

    # Heterogeneous treatment effect (bigger uplift for COD-prone)
    uplift = (
        0.35*(1 - df["past_prepaid_ratio"])
        + 0.6*df["user_rto_rate"]
        + 0.2*(df["pincode_rto_rate"])
        - 0.1*(df["basket_value"]/2000.0)
        + 0.05*(df["device_type"]=="android_lowend").astype(int)
    )

    # Clamp uplift to sane range then add when treated
    uplift = np.clip(uplift, 0.0, 1.2)
    z_treated = z + df["treatment"]*uplift

    p = 1/(1+np.exp(-z_treated))
    df["paid_prepaid"] = np.random.binomial(1, np.clip(p, 0.001, 0.999))
    return df

def train_models(df: pd.DataFrame):
    # T-learner: two models trained on treated vs control to predict P(prepaid)
    feat_cols_num = ["past_prepaid_ratio","user_rto_rate","basket_value","pincode_rto_rate",
                     "hour_of_day","courier_sla_days","network_score","category_id"]
    feat_cols_cat = ["device_type"]

    X = df[feat_cols_num + feat_cols_cat]
    y = df["paid_prepaid"].values
    t = df["treatment"].values.astype(bool)

    preproc = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), feat_cols_cat),
        ("num", "passthrough", feat_cols_num)
    ])

    clf = GradientBoostingClassifier(random_state=1337)
    pipe_treated = Pipeline([("prep", preproc), ("clf", clf)])
    pipe_control = Pipeline([("prep", preproc), ("clf", GradientBoostingClassifier(random_state=42))])

    pipe_treated.fit(X[t], y[t])
    pipe_control.fit(X[~t], y[~t])

    # quick sanity AUCs
    auc_t = roc_auc_score(y[t], pipe_treated.predict_proba(X[t])[:,1]) if t.sum() > 0 else np.nan
    auc_c = roc_auc_score(y[~t], pipe_control.predict_proba(X[~t])[:,1]) if (~t).sum() > 0 else np.nan
    print(f"[TRAIN] AUC treated={auc_t:.3f} control={auc_c:.3f}")

    dump(pipe_treated, os.path.join(MODELS_DIR, "model_treated.joblib"))
    dump(pipe_control, os.path.join(MODELS_DIR, "model_control.joblib"))

def ensure_models():
    mt = os.path.join(MODELS_DIR, "model_treated.joblib")
    mc = os.path.join(MODELS_DIR, "model_control.joblib")
    if not (os.path.exists(mt) and os.path.exists(mc)):
        print("[BOOT] Training models on synthetic data...")
        df = generate_synthetic(25000)
        train_models(df)

def load_models():
    mt = load(os.path.join(MODELS_DIR, "model_treated.joblib"))
    mc = load(os.path.join(MODELS_DIR, "model_control.joblib"))
    return mt, mc

# ------------------------ Address reliability ------------------------

def _addr_hash(address_str: str) -> str:
    return hashlib.sha256(address_str.strip().lower().encode("utf-8")).hexdigest()

def update_address_outcome(pincode: str, address_str: str, outcome: str):
    # outcome ∈ {"delivered","rto","ndr"}
    h = _addr_hash(address_str)
    now = int(time.time())
    conn = db(); c = conn.cursor()
    c.execute("SELECT address_hash FROM addresses WHERE address_hash=?", (h,))
    exists = c.fetchone() is not None
    if not exists:
        c.execute("INSERT INTO addresses(address_hash,pincode,delivered_success,rto_count,ndr_count,last_update_ts) VALUES(?,?,?,?,?,?)",
                  (h, pincode, 0,0,0,now))
    if outcome == "delivered":
        c.execute("UPDATE addresses SET delivered_success=delivered_success+1,last_update_ts=? WHERE address_hash=?", (now,h))
    elif outcome == "rto":
        c.execute("UPDATE addresses SET rto_count=rto_count+1,last_update_ts=? WHERE address_hash=?", (now,h))
    elif outcome == "ndr":
        c.execute("UPDATE addresses SET ndr_count=ndr_count+1,last_update_ts=? WHERE address_hash=?", (now,h))
    else:
        conn.close(); raise ValueError("invalid outcome")
    conn.commit(); conn.close()

def address_reliability(pincode: str, address_str: str) -> Dict[str, Any]:
    h = _addr_hash(address_str)
    conn = db(); c = conn.cursor()
    c.execute("SELECT delivered_success,rto_count,ndr_count FROM addresses WHERE address_hash=?", (h,))
    row = c.fetchone()
    delivered, rto, ndr = (row if row else (0,0,0))
    total = delivered + rto + ndr

    # Empirical success with Laplace smoothing
    alpha = 1.0
    success_rate = (delivered + alpha) / (total + 3*alpha) if total>0 else 0.5

    # Penalize if pincode historically bad (proxy via stored rows)
    c.execute("SELECT SUM(delivered_success),SUM(rto_count),SUM(ndr_count) FROM addresses WHERE pincode=?", (pincode,))
    prow = c.fetchone()
    if prow and prow[0] is not None:
        p_del, p_rto, p_ndr = prow
        p_tot = (p_del or 0) + (p_rto or 0) + (p_ndr or 0)
        p_success = (p_del + 3) / (p_tot + 9) if p_tot>0 else 0.6
    else:
        p_success = 0.6

    # Score [0,1]: 70% weight address, 30% pincode baseline
    score = 0.7*success_rate + 0.3*p_success
    conn.close()
    return {
        "address_hash": h,
        "success_rate": success_rate,
        "pincode_success_rate": p_success,
        "reliability_score": float(np.clip(score, 0, 1)),
        "samples_seen": total
    }

# ------------------------ Payment orchestrator (simulated) ------------------------

def simulate_psp_attempt(amount: float, psp: str, network_score: float) -> bool:
    # naive simulation: higher network_score => higher success; PSPs differ slightly
    base = 0.88 * network_score + 0.1
    tweak = {"upi_psp_a": +0.03, "upi_psp_b": -0.02, "upi_psp_c": +0.00}.get(psp, 0.0)
    prob = np.clip(base + tweak, 0.05, 0.98)
    return random.random() < prob

def orchestrate_payment(order_id: str, amount: float, network_score: float) -> Dict[str, Any]:
    for psp in CFG.PSPS:
        ok = simulate_psp_attempt(amount, psp, network_score)
        if ok:
            # store success
            conn = db(); c = conn.cursor()
            c.execute("INSERT INTO payments(order_id,method,amount,success,psp_used,created_ts) VALUES(?,?,?,?,?,?)",
                      (order_id, "UPI", amount, 1, psp, int(time.time())))
            conn.commit(); conn.close()
            return {"success": True, "psp": psp}
    # store failure
    conn = db(); c = conn.cursor()
    c.execute("INSERT INTO payments(order_id,method,amount,success,psp_used,created_ts) VALUES(?,?,?,?,?,?)",
              (order_id, "UPI", amount, 0, CFG.PSPS[-1], int(time.time())))
    conn.commit(); conn.close()
    return {"success": False, "psp": CFG.PSPS[-1]}

# ------------------------ Uplift offer decision ------------------------

class FeatureInput(BaseModel):
    user_id: Optional[str] = None
    past_prepaid_ratio: float
    user_rto_rate: float
    basket_value: float
    category_id: int
    pincode: str
    pincode_rto_rate: float
    device_type: str
    hour_of_day: int
    courier_sla_days: int
    network_score: float

class TreatmentPerk(BaseModel):
    code: str
    display: str
    unit_cost: float
    pg_fee_rate: Optional[float] = None  # default if None

class DecideOfferRequest(BaseModel):
    features: FeatureInput
    candidate_perks: List[TreatmentPerk]

class OfferDecision(BaseModel):
    recommend: bool
    chosen_perk: Optional[TreatmentPerk] = None
    expected_value: float = 0.0
    delta_prepaid_prob: float = 0.0
    breakdown: Dict[str, Any] = Field(default_factory=dict)

def predict_probas(models, xdf: pd.DataFrame) -> Dict[str, float]:
    mt, mc = models
    p_t = float(mt.predict_proba(xdf)[0,1])
    p_c = float(mc.predict_proba(xdf)[0,1])
    return {"p_treated": p_t, "p_control": p_c, "delta": p_t - p_c}

def offer_ev(delta_p: float, basket_value: float, perk_cost: float, pg_fee_rate: float) -> Dict[str, float]:
    # Expected savings if switching from COD to prepaid:
    # RTO delta + COD fee avoided - incentive - PG fee
    rto_saving = (CFG.COD_RTO_RATE - CFG.PREPAID_RTO_RATE) * CFG.RTO_COST
    cod_fee_saving = CFG.COD_FEE
    pg_fee = basket_value * pg_fee_rate
    ev = delta_p * (rto_saving + cod_fee_saving) - perk_cost - pg_fee
    return {"ev": float(ev), "rto_saving": rto_saving, "cod_fee_saving": cod_fee_saving, "pg_fee": pg_fee}

def decide_offer(models, req: DecideOfferRequest) -> OfferDecision:
    f = req.features
    xdf = pd.DataFrame([{
        "past_prepaid_ratio": f.past_prepaid_ratio,
        "user_rto_rate": f.user_rto_rate,
        "basket_value": f.basket_value,
        "category_id": f.category_id,
        "pincode_rto_rate": f.pincode_rto_rate,
        "device_type": f.device_type,
        "hour_of_day": f.hour_of_day,
        "courier_sla_days": f.courier_sla_days,
        "network_score": f.network_score
    }])
    probs = predict_probas(models, xdf)
    delta = probs["delta"]

    best = None
    best_ev = -1e9
    breakdown = {"p_treated": probs["p_treated"], "p_control": probs["p_control"], "perks": []}
    for perk in req.candidate_perks:
        pgr = perk.pg_fee_rate if perk.pg_fee_rate is not None else CFG.PG_FEE_RATE_DEFAULT
        evd = offer_ev(delta, f.basket_value, perk.unit_cost, pgr)
        breakdown["perks"].append({"code": perk.code, "display": perk.display, **evd})
        if evd["ev"] > best_ev:
            best_ev = evd["ev"]; best = perk

    recommend = best_ev >= CFG.MIN_EV_TO_SHOW
    return OfferDecision(
        recommend = recommend,
        chosen_perk = best if recommend else None,
        expected_value = float(best_ev) if recommend else 0.0,
        delta_prepaid_prob = float(delta),
        breakdown = breakdown
    )

# ------------------------ Post-order conversion flow ------------------------

def within_conversion_window(created_ts: int) -> bool:
    return int(time.time()) - created_ts <= CFG.CONVERSION_WINDOW_MIN * 60

def get_order(order_id: str) -> Optional[Dict[str, Any]]:
    conn = db(); c = conn.cursor()
    c.execute("SELECT order_id,user_id,cod,basket_value,category_id,pincode,created_ts,converted_prepaid FROM orders WHERE order_id=?", (order_id,))
    row = c.fetchone(); conn.close()
    if not row: return None
    keys = ["order_id","user_id","cod","basket_value","category_id","pincode","created_ts","converted_prepaid"]
    rec = dict(zip(keys, row))
    rec["cod"] = bool(rec["cod"]); rec["converted_prepaid"] = bool(rec["converted_prepaid"])
    return rec

def mark_converted(order_id: str):
    conn = db(); c = conn.cursor()
    c.execute("UPDATE orders SET converted_prepaid=1 WHERE order_id=?", (order_id,))
    conn.commit(); conn.close()

# ------------------------ FastAPI ------------------------

app = FastAPI(title="Prepaid Uplift Engine (Monolith)", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TrainRequest(BaseModel):
    rows: int = 30000

class AddressEvent(BaseModel):
    pincode: str
    address_str: str
    outcome: str  # delivered|rto|ndr

class OrderPlaced(BaseModel):
    order_id: str
    user_id: str
    cod: bool
    basket_value: float
    category_id: int
    pincode: str

class AddressScoreRequest(BaseModel):
    pincode: str
    address_str: str

class PayRequest(BaseModel):
    order_id: str
    amount: float
    network_score: float

class ConversionRequest(BaseModel):
    order_id: str

@app.on_event("startup")
def _startup():
    ensure_schema()
    ensure_models()
    app.state.models = load_models()
    print("[BOOT] Ready.")

@app.get("/health")
def health():
    return {"ok": True, "ts": int(time.time())}
# --- Metrics & reset (add to your file) ---
@app.get("/metrics")
def metrics():
    conn = db(); c = conn.cursor()

    # Orders
    c.execute("SELECT COUNT(*) FROM orders")
    total_orders = c.fetchone()[0] or 0

    c.execute("SELECT COUNT(*) FROM orders WHERE cod=1")
    cod_orders = c.fetchone()[0] or 0

    c.execute("SELECT COUNT(*) FROM orders WHERE converted_prepaid=1")
    converted = c.fetchone()[0] or 0

    # Offers
    c.execute("SELECT COUNT(*) FROM offers")
    offers_made = c.fetchone()[0] or 0

    c.execute("SELECT COUNT(*) FROM offers WHERE accepted=1")
    offers_accepted = c.fetchone()[0] or 0

    # Incentive spend (accepted only)
    c.execute("SELECT COALESCE(SUM(perk_cost),0) FROM offers WHERE accepted=1")
    incentive_spend = float(c.fetchone()[0] or 0.0)

    # PG fees estimate on converted orders
    c.execute("SELECT COALESCE(SUM(basket_value),0) FROM orders WHERE converted_prepaid=1")
    sum_basket_converted = float(c.fetchone()[0] or 0.0)
    pg_fees_est = sum_basket_converted * CFG.PG_FEE_RATE_DEFAULT

    # Savings estimate from COD→prepaid shift
    rto_saving = (CFG.COD_RTO_RATE - CFG.PREPAID_RTO_RATE) * CFG.RTO_COST
    cod_fee_saving = CFG.COD_FEE
    estimated_savings = converted * (rto_saving + cod_fee_saving) - incentive_spend - pg_fees_est

    # Prepaid share (among all orders, treat converted COD as prepaid)
    prepaid_orders = converted  # minimal demo; add direct-prepaid if you log them
    prepaid_share = (prepaid_orders / total_orders) if total_orders else 0.0

    payload = {
        "totals": {
            "orders_all": total_orders,
            "orders_cod": cod_orders,
            "orders_converted_prepaid": converted,
            "offers_made": offers_made,
            "offers_accepted": offers_accepted
        },
        "money": {
            "incentive_spend": round(incentive_spend, 2),
            "pg_fees_est": round(pg_fees_est, 2),
            "estimated_savings": round(estimated_savings, 2),
            "assumptions": {
                "cod_rto_rate": CFG.COD_RTO_RATE,
                "prepaid_rto_rate": CFG.PREPAID_RTO_RATE,
                "rto_cost": CFG.RTO_COST,
                "cod_fee_saved": CFG.COD_FEE,
                "pg_fee_rate": CFG.PG_FEE_RATE_DEFAULT
            }
        },
        "ratios": {
            "prepaid_share": round(prepaid_share, 3),
            "cod_to_prepaid_conversion_rate": round((converted / cod_orders) if cod_orders else 0.0, 3)
        }
    }
    conn.close()
    return payload

@app.post("/reset_demo")
def reset_demo():
    conn = db(); c = conn.cursor()
    for tbl in ["offers","payments","orders","addresses"]:
        c.execute(f"DELETE FROM {tbl}")
    conn.commit(); conn.close()
    return {"reset": True}


@app.post("/train")
def retrain(req: TrainRequest):
    df = generate_synthetic(req.rows)
    train_models(df)
    app.state.models = load_models()
    return {"trained_on_rows": len(df)}

@app.post("/decide_offer", response_model=OfferDecision)
def api_decide(req: DecideOfferRequest):
    try:
        return decide_offer(app.state.models, req)
    except Exception as e:
        raise HTTPException(400, str(e))

@app.post("/address/event")
def api_address_event(evt: AddressEvent):
    update_address_outcome(evt.pincode, evt.address_str, evt.outcome)
    return {"updated": True}

@app.post("/address/score")
def api_address_score(req: AddressScoreRequest):
    return address_reliability(req.pincode, req.address_str)

@app.post("/event/order_placed")
def api_order_placed(order: OrderPlaced):
    conn = db(); c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO orders(order_id,user_id,cod,basket_value,category_id,pincode,created_ts,converted_prepaid) VALUES(?,?,?,?,?,?,?,COALESCE((SELECT converted_prepaid FROM orders WHERE order_id=?),0))",
              (order.order_id, order.user_id, int(order.cod), order.basket_value, order.category_id, order.pincode, int(time.time()), order.order_id))
    conn.commit(); conn.close()
    return {"stored": True}

@app.post("/pay")
def api_pay(req: PayRequest):
    return orchestrate_payment(req.order_id, req.amount, req.network_score)

@app.post("/post_order_conversion")
def api_convert(req: ConversionRequest):
    od = get_order(req.order_id)
    if not od:
        raise HTTPException(404, "order not found")
    if not od["cod"]:
        return {"skipped": True, "reason": "not COD"}
    if od["converted_prepaid"]:
        return {"skipped": True, "reason": "already converted"}
    if not within_conversion_window(od["created_ts"]):
        return {"skipped": True, "reason": "window expired"}

    # Mock user features for decision; in prod, fetch real telemetry
    features = FeatureInput(
        user_id=od["user_id"],
        past_prepaid_ratio=0.15,
        user_rto_rate=0.30,
        basket_value=od["basket_value"],
        category_id=od["category_id"],
        pincode=od["pincode"],
        pincode_rto_rate=0.20,
        device_type="android_lowend",
        hour_of_day=datetime.now().hour,
        courier_sla_days=3,
        network_score=0.5
    )
    perks = [
        TreatmentPerk(code="cashback_20", display="₹20 Wallet Cashback", unit_cost=20.0, pg_fee_rate=CFG.PG_FEE_RATE_DEFAULT),
        TreatmentPerk(code="priority_dispatch", display="Priority Dispatch (24h)", unit_cost=8.0, pg_fee_rate=CFG.PG_FEE_RATE_DEFAULT),
        TreatmentPerk(code="free_shipping", display="Free Shipping", unit_cost=18.0, pg_fee_rate=CFG.PG_FEE_RATE_DEFAULT),
        TreatmentPerk(code="extended_return", display="Extended Return (45 days)", unit_cost=5.0, pg_fee_rate=CFG.PG_FEE_RATE_DEFAULT),
    ]
    decision = decide_offer(app.state.models, DecideOfferRequest(features=features, candidate_perks=perks))
    if not decision.recommend:
        return {"offer": None, "reason": "no positive EV"}

    # Record offer
    conn = db(); c = conn.cursor()
    c.execute("INSERT INTO offers(order_id,user_id,perk_code,perk_cost,pg_fee_rate,offered_ts,accepted) VALUES(?,?,?,?,?,?,0)",
              (od["order_id"], od["user_id"], decision.chosen_perk.code, decision.chosen_perk.unit_cost, decision.chosen_perk.pg_fee_rate or CFG.PG_FEE_RATE_DEFAULT, int(time.time())))
    conn.commit(); conn.close()

    # Pretend we sent WA/push with a pay link; attempt payment immediately for demo
    pay = orchestrate_payment(od["order_id"], od["basket_value"], features.network_score)
    if pay["success"]:
        mark_converted(od["order_id"])
        # mark offer accepted
        conn = db(); c = conn.cursor()
        c.execute("UPDATE offers SET accepted=1 WHERE order_id=?", (od["order_id"],))
        conn.commit(); conn.close()
        return {
            "offer": decision.chosen_perk.model_dump(),
            "expected_value": decision.expected_value,
            "delta_prepaid_prob": decision.delta_prepaid_prob,
            "payment": {"success": True, "psp": pay["psp"]},
            "status": "converted_to_prepaid"
        }
    else:
        return {
            "offer": decision.chosen_perk.model_dump(),
            "expected_value": decision.expected_value,
            "delta_prepaid_prob": decision.delta_prepaid_prob,
            "payment": {"success": False, "psp": pay["psp"]},
            "status": "payment_failed_try_fallback_link"
        }


@app.get("/ui", response_class=HTMLResponse)
def ui():
    return """
<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>Prepaid Uplift Demo — Kiosk</title>
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
  :root { --bg:#0b0f19; --panel:#111827; --muted:#9ca3af; --line:#1f2937; --txt:#e6e6e6; --accent:#0ea5e9; --ok:#10b981; --warn:#f59e0b; --bad:#ef4444; }
  * { box-sizing:border-box }
  body { margin:0; background:var(--bg); color:var(--txt); font:15px/1.5 system-ui, -apple-system, Segoe UI, Roboto, Arial }
  header { padding:18px 20px; border-bottom:1px solid var(--line); display:flex; align-items:center; justify-content:space-between; }
  .title { font-weight:700; font-size:18px }
  .row { display:flex; gap:12px; align-items:center }
  .pill { padding:6px 10px; border:1px solid var(--line); border-radius:999px; color:var(--muted) }
  main { padding:18px; display:grid; grid-template-columns: 360px 1fr; gap:18px }
  .left, .right { display:flex; flex-direction:column; gap:18px }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px }
  h2 { margin:0 0 10px; font-size:16px }
  h3 { margin:6px 0; font-size:14px; color:var(--muted) }
  button { background:var(--accent); color:#03141a; border:none; padding:10px 14px; border-radius:10px; font-weight:700; cursor:pointer }
  button.secondary { background:#1f2937; color:var(--txt) }
  button.ghost { background:transparent; border:1px solid var(--line); color:var(--txt) }
  .kpis { display:grid; grid-template-columns: repeat(3,1fr); gap:12px }
  .kpi { padding:12px; border:1px solid var(--line); border-radius:12px; background:#0b1220 }
  .kpi .val { font-size:22px; font-weight:800 }
  .kpi .lbl { color:var(--muted) }
  .mono { font-family: ui-monospace,SFMono-Regular,Menlo,Consolas,monospace }
  .log { background:#0b1220; border:1px solid #334155; border-radius:12px; padding:12px; height:240px; overflow:auto; white-space:pre-wrap }
  .narrate { min-height:160px; background:#0b1220; border:1px dashed #334155; border-radius:12px; padding:12px; font-size:15px }
  .muted { color:var(--muted) }
  .grid { display:grid; gap:12px; grid-template-columns: repeat(auto-fill,minmax(280px,1fr)); }
  .hint { font-size:12px; color:var(--muted) }
  .ok { color:var(--ok) } .bad { color:var(--bad) } .warn { color:var(--warn) }
  .footer { padding:10px 18px; border-top:1px solid var(--line); color:var(--muted) }
  .hide { display:none }
</style>
</head>
<body>
<header>
  <div class="row">
    <div class="title">Prepaid Uplift Demo</div>
    <div class="pill">Silent Kiosk UI</div>
  </div>
  <div class="row">
    <button id="btnAutoplay">Autoplay</button>
    <button class="secondary" id="btnReplay">Replay</button>
    <button class="ghost" id="btnReset">Reset</button>
  </div>
</header>

<main>
  <section class="left">
    <div class="card">
      <h2>Live KPIs</h2>
      <div class="kpis">
        <div class="kpi"><div class="val" id="k1">0</div><div class="lbl">COD → Prepaid conversions</div></div>
        <div class="kpi"><div class="val" id="k2">0.00</div><div class="lbl">Estimated savings (₹)</div></div>
        <div class="kpi"><div class="val" id="k3">0%</div><div class="lbl">COD→Prepaid conversion rate</div></div>
      </div>
      <h3>Assumptions</h3>
      <div class="grid mono" id="assump"></div>
    </div>

    <div class="card">
      <h2>Narration (auto-typing)</h2>
      <div id="narr" class="narrate"></div>
      <div class="hint">Tip: add <span class="mono">?autoplay=1&amp;kiosk=1</span> to the URL for a clean, hands-free recording.</div>
    </div>

    <div class="card">
      <h2>Event log</h2>
      <div id="log" class="log mono"></div>
    </div>
  </section>

  <section class="right">
    <div class="card">
      <h2>Step 1 · Health</h2>
      <div class="row"><button id="bHealth">Ping</button></div>
      <pre class="mono log" id="oHealth"></pre>
    </div>

    <div class="card">
      <h2>Step 2 · Decide Offer</h2>
      <div class="hint">Targeted perk based on uplift and EV math.</div>
      <textarea id="decideBody" rows="10" class="mono" style="width:100%; background:#0b1220; color:#e6e6e6; border:1px solid #334155; border-radius:10px; padding:10px">{
  "features": {
    "user_id": "u_demo",
    "past_prepaid_ratio": 0.10,
    "user_rto_rate": 0.40,
    "basket_value": 549,
    "category_id": 5,
    "pincode": "560092",
    "pincode_rto_rate": 0.25,
    "device_type": "android_lowend",
    "hour_of_day": 21,
    "courier_sla_days": 3,
    "network_score": 0.7
  },
  "candidate_perks": [
    {"code":"priority_dispatch","display":"Priority Dispatch (24h)","unit_cost":8.0,"pg_fee_rate":0.015},
    {"code":"free_shipping","display":"Free Shipping","unit_cost":18.0,"pg_fee_rate":0.015},
    {"code":"cashback_20","display":"₹20 Wallet Cashback","unit_cost":20.0,"pg_fee_rate":0.015},
    {"code":"extended_return","display":"Extended Return (45 days)","unit_cost":5.0,"pg_fee_rate":0.015}
  ]
}</textarea>
      <div class="row"><button id="bDecide">Decide offer</button></div>
      <pre class="mono log" id="oDecide"></pre>
    </div>

    <div class="card">
      <h2>Step 3 · COD → Prepaid</h2>
      <div class="hint">Creates a COD order, then tries conversion within 45 min.</div>
      <div class="row">
        <input id="orderId" class="mono" placeholder="Order ID" style="flex:1; background:#0b1220; color:#e6e6e6; border:1px solid #334155; border-radius:10px; padding:8px" />
        <button class="secondary" id="bCreate">Create COD</button>
        <button id="bConvert">Convert</button>
      </div>
      <pre class="mono log" id="oConvert"></pre>
    </div>

    <div class="card">
      <h2>Step 4 · Address Reliability</h2>
      <div class="row">
        <input id="pin" class="mono" value="110059" style="width:120px; background:#0b1220; color:#e6e6e6; border:1px solid #334155; border-radius:10px; padding:8px" />
        <input id="addr" class="mono" value="H-12, JJ Colony, Uttam Nagar" style="flex:1; background:#0b1220; color:#e6e6e6; border:1px solid #334155; border-radius:10px; padding:8px" />
      </div>
      <div class="row" style="margin-top:8px">
        <button class="secondary" id="bAddrDeliver">Log delivered</button>
        <button class="secondary" id="bAddrRTO">Log RTO</button>
        <button class="secondary" id="bAddrNDR">Log NDR</button>
        <button id="bAddrScore">Score</button>
      </div>
      <pre class="mono log" id="oAddr"></pre>
    </div>
  </section>
</main>

<div class="footer mono">Made for silent screen-recording: KPIs update live, captions auto-type, and the flow can autoplay.</div>

<script>
const narr = document.getElementById('narr');
const logEl = document.getElementById('log');
const qs = new URLSearchParams(location.search);
const kiosk = qs.get('kiosk') === '1';
if (kiosk) {
  document.querySelector('header .row').classList.add('hide'); // hide buttons for clean shot
}

function j(d){ return JSON.stringify(d, null, 2); }
function log(s){ logEl.textContent += (s + "\\n"); logEl.scrollTop = logEl.scrollHeight; }
function set(id, v){ document.getElementById(id).textContent = v; }
function fmtINR(n){ return (Math.round(n*100)/100).toLocaleString('en-IN'); }

async function type(lines, speed=18){
  narr.innerHTML = "";
  for (const line of lines){
    const p = document.createElement('div');
    narr.appendChild(p);
    for (let i=0;i<line.length;i++){
      p.textContent = line.slice(0, i+1);
      await new Promise(r=>setTimeout(r, speed));
    }
    await new Promise(r=>setTimeout(r, 350));
  }
}

async function GET(path){ const r = await fetch(path); return r.json(); }
async function POST(path, body){ const r = await fetch(path, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)}); return r.json(); }

async function refreshKPIs(){
  const m = await GET('/metrics');
  set('k1', m.totals.orders_converted_prepaid || 0);
  set('k2', fmtINR(m.money.estimated_savings || 0));
  set('k3', ((m.ratios.cod_to_prepaid_conversion_rate || 0)*100).toFixed(1) + '%');
  const a = m.money.assumptions;
  document.getElementById('assump').innerHTML = `
    <div>COD RTO: ${(a.cod_rto_rate*100).toFixed(0)}%</div>
    <div>Prepaid RTO: ${(a.prepaid_rto_rate*100).toFixed(0)}%</div>
    <div>RTO cost: ₹${fmtINR(a.rto_cost)}</div>
    <div>COD fee saved: ₹${fmtINR(a.cod_fee_saved)}</div>
    <div>PG fee rate: ${(a.pg_fee_rate*100).toFixed(1)}%</div>
  `;
}

function randOrderId(){ return 'O' + Date.now().toString().slice(-9); }

async function stepHealth(){
  await type(["Step 1: Backend is up.", "We’ll ping /health." ]);
  const d = await GET('/health');
  document.getElementById('oHealth').textContent = j(d);
  log('Health OK');
}

async function stepDecide(){
  await type(["Step 2: Decide a perk only if it increases prepaid profitably.", "We compute uplift (Δp) and EV per perk, then pick the best."]);
  const raw = document.getElementById('decideBody').value;
  const body = JSON.parse(raw);
  const d = await POST('/decide_offer', body);
  document.getElementById('oDecide').textContent = j(d);
  log('Offer decided: ' + (d.recommend ? d.chosen_perk.code : 'none'));
}

async function stepCreateConvert(){
  await type(["Step 3: Create a COD order, then offer the perk for a 45-minute upgrade window.", "We simulate PSP fallback to avoid payment failures."]);
  const oid = randOrderId();
  document.getElementById('orderId').value = oid;
  const placed = await POST('/event/order_placed', { order_id: oid, user_id:'u_demo', cod:true, basket_value: 549, category_id:5, pincode:'560092' });
  const conv = await POST('/post_order_conversion', { order_id: oid });
  document.getElementById('oConvert').textContent = j({placed, conv});
  log('Order ' + oid + ' convert status: ' + (conv.status || conv.reason));
  await refreshKPIs();
}

async function stepAddress(){
  await type(["Step 4: Address reliability. We track delivered / RTO / NDR at the address hash with smoothing.", "This lets us gate risky CODs without blanket bans."]);
  const pin = document.getElementById('pin').value;
  const addr = document.getElementById('addr').value;
  await POST('/address/event', { pincode: pin, address_str: addr, outcome: 'rto' });
  await POST('/address/event', { pincode: pin, address_str: addr, outcome: 'delivered' });
  const score = await POST('/address/score', { pincode: pin, address_str: addr });
  document.getElementById('oAddr').textContent = j(score);
  log('Address score: ' + score.reliability_score.toFixed(3));
}

async function autoplay(){
  await refreshKPIs();
  await type(["Autoplay: end-to-end flow will run with captions.","No narration required."]);
  await stepHealth();
  await stepDecide();
  await stepCreateConvert();
  await stepAddress();
  await type(["Demo complete.", "Use Replay to run again or Reset for a clean slate."]);
}

document.getElementById('bHealth').onclick = stepHealth;
document.getElementById('bDecide').onclick = stepDecide;
document.getElementById('bCreate').onclick = async ()=>{
  const oid = randOrderId();
  document.getElementById('orderId').value = oid;
  const r = await POST('/event/order_placed', { order_id: oid, user_id:'u_demo', cod:true, basket_value: 549, category_id:5, pincode:'560092' });
  document.getElementById('oConvert').textContent = j({placed:r});
  log('Created COD order ' + oid);
  await refreshKPIs();
};
document.getElementById('bConvert').onclick = async ()=>{
  const oid = document.getElementById('orderId').value.trim() || randOrderId();
  const conv = await POST('/post_order_conversion', { order_id: oid });
  document.getElementById('oConvert').textContent = j({convert:conv});
  log('Order ' + oid + ' convert: ' + (conv.status || conv.reason));
  await refreshKPIs();
};

document.getElementById('bAddrDeliver').onclick = async ()=>{
  const pin = document.getElementById('pin').value, addr = document.getElementById('addr').value;
  const r = await POST('/address/event', { pincode: pin, address_str: addr, outcome:'delivered' });
  document.getElementById('oAddr').textContent = j(r);
};
document.getElementById('bAddrRTO').onclick = async ()=>{
  const pin = document.getElementById('pin').value, addr = document.getElementById('addr').value;
  const r = await POST('/address/event', { pincode: pin, address_str: addr, outcome:'rto' });
  document.getElementById('oAddr').textContent = j(r);
};
document.getElementById('bAddrNDR').onclick = async ()=>{
  const pin = document.getElementById('pin').value, addr = document.getElementById('addr').value;
  const r = await POST('/address/event', { pincode: pin, address_str: addr, outcome:'ndr' });
  document.getElementById('oAddr').textContent = j(r);
};
document.getElementById('bAddrScore').onclick = async ()=>{
  const pin = document.getElementById('pin').value, addr = document.getElementById('addr').value;
  const r = await POST('/address/score', { pincode: pin, address_str: addr });
  document.getElementById('oAddr').textContent = j(r);
};

document.getElementById('btnAutoplay').onclick = autoplay;
document.getElementById('btnReplay').onclick = autoplay;
document.getElementById('btnReset').onclick = async ()=>{
  await POST('/reset_demo', {});
  log('Demo reset.');
  await refreshKPIs();
};

refreshKPIs();
if (qs.get('autoplay') === '1') autoplay();
</script>
</body>
</html>
"""
