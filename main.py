from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from collections import defaultdict, deque
import time
import hmac
import hashlib
import json
import os

app = FastAPI(
    title="Zero Sus — Real-Time Merchant UPI Fraud API",
    description="Sub-100ms Streaming Graph Anomaly, Cash-Out Ring & Razorpay Webhook Engine",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- IN-MEMORY GRAPH & STATE ----------
tx_timestamps = defaultdict(deque)
device_accounts = defaultdict(set)
receiver_fan_in = defaultdict(deque)
pair_history = defaultdict(deque)
graph_adj = defaultdict(set)
node_risk = defaultdict(float)
frozen_accounts = set()
edges_log = deque(maxlen=200)
recent_events = deque(maxlen=50)
latencies = deque(maxlen=1000)

stats = {"total": 0, "approved": 0, "flagged": 0, "blocked": 0, "amount_saved": 0.0}

class Transaction(BaseModel):
    sender: str
    receiver: str
    amount: float
    device_id: str = "dev_default"


# ---------- CORE < 100ms SCORING FUNCTION ----------
def evaluate_transaction(tx: Transaction, source: str = "direct_api", payment_id: str = None):
    start_time = time.perf_counter()
    now = time.time()
    reasons = []
    self_risk = 0.0

    if tx.sender in frozen_accounts or tx.receiver in frozen_accounts:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 3)
        stats["total"] += 1
        stats["blocked"] += 1
        stats["amount_saved"] += tx.amount
        latencies.append(latency_ms)
        result = {
            "payment_id": payment_id,
            "source": source,
            "sender": tx.sender,
            "receiver": tx.receiver,
            "amount_inr": tx.amount,
            "decision": "BLOCK",
            "risk_score": 100.0,
            "latency_ms": latency_ms,
            "sla_under_100ms": latency_ms < 100,
            "reasons": ["Account already frozen as part of a detected fraud ring"],
            "gnn_breakdown": {"self_risk": 100.0, "neighbor_avg_risk": 100.0}
        }
        recent_events.appendleft(result)
        return result

    # --- TIER 1: RULE-BASED VALIDATOR ---
    sender_q = tx_timestamps[tx.sender]
    sender_q.append(now)
    while sender_q and now - sender_q[0] > 60:
        sender_q.popleft()

    if len(sender_q) >= 5:
        self_risk += 45.0
        reasons.append(f"Velocity Burst: {len(sender_q)} transfers in 60s")

    pair_key = (tx.sender, tx.receiver)
    pair_q = pair_history[pair_key]
    is_new_pair = len(pair_q) == 0
    pair_q.append(now)
    while pair_q and now - pair_q[0] > 60:
        pair_q.popleft()

    if is_new_pair and tx.amount >= 25000:
        self_risk += 30.0
        reasons.append(f"Suspicious Pairing: High first-time transfer (₹{tx.amount:,.0f})")
    elif len(pair_q) >= 3:
        self_risk += 35.0
        reasons.append(f"Repeated Pairing: {len(pair_q)} transfers to same account in 60s")

    # --- TIER 2: STREAMING GRAPH & GNN PROPAGATION ---
    graph_adj[tx.sender].add(tx.receiver)
    graph_adj[tx.receiver].add(tx.sender)
    device_accounts[tx.device_id].add(tx.sender)

    shared_count = len(device_accounts[tx.device_id])
    if shared_count >= 3:
        self_risk += 45.0
        reasons.append(f"Synthetic ID Cluster: {shared_count} accounts share {tx.device_id}")

    fan_in_q = receiver_fan_in[tx.receiver]
    fan_in_q.append((now, tx.sender))
    while fan_in_q and now - fan_in_q[0][0] > 60:
        fan_in_q.popleft()

    unique_senders = {s for _, s in fan_in_q}
    if len(unique_senders) >= 4:
        self_risk += 55.0
        reasons.append(f"Cash-Out Mule Ring: {len(unique_senders)} accounts funneling into {tx.receiver}")

    self_risk = min(self_risk, 100.0)

    neighbors = graph_adj[tx.sender].union(graph_adj[tx.receiver])
    neighbor_risks = [node_risk[n] for n in neighbors if n not in (tx.sender, tx.receiver)]
    neighbor_avg = sum(neighbor_risks) / len(neighbor_risks) if neighbor_risks else 0.0

    final_risk = round(min(100.0, 0.65 * self_risk + 0.35 * neighbor_avg), 1)
    if neighbor_avg >= 40.0 and not any("GNN" in r for r in reasons):
        reasons.append(f"GNN Ring Propagation: Connected to high-risk cluster (avg {neighbor_avg:.1f})")

    node_risk[tx.sender] = max(node_risk[tx.sender] * 0.8, final_risk)
    node_risk[tx.receiver] = max(node_risk[tx.receiver] * 0.8, final_risk)

    if final_risk >= 70.0:
        decision = "BLOCK"
        stats["blocked"] += 1
        stats["amount_saved"] += tx.amount
    elif final_risk >= 35.0:
        decision = "FLAG"
        stats["flagged"] += 1
    else:
        decision = "APPROVE"
        stats["approved"] += 1

    stats["total"] += 1
    latency_ms = round((time.perf_counter() - start_time) * 1000, 3)
    latencies.append(latency_ms)

    edges_log.append({
        "from": tx.sender,
        "to": tx.receiver,
        "amount": tx.amount,
        "decision": decision,
        "risk": final_risk
    })

    result = {
        "payment_id": payment_id,
        "source": source,
        "sender": tx.sender,
        "receiver": tx.receiver,
        "amount_inr": tx.amount,
        "decision": decision,
        "risk_score": final_risk,
        "latency_ms": latency_ms,
        "sla_under_100ms": latency_ms < 100,
        "reasons": reasons if reasons else ["Normal behavior — within safe limits"],
        "gnn_breakdown": {
            "formula": "0.65 * SelfRisk + 0.35 * Mean(NeighborRisk)",
            "self_risk": round(self_risk, 1),
            "neighbor_avg_risk": round(neighbor_avg, 1),
            "connected_neighbors": len(neighbors)
        }
    }
    recent_events.appendleft(result)
    return result


# ---------- HEALTH CHECK (Render ke liye zaroori) ----------
@app.get("/")
def home():
    return {
        "service": "Zero Sus Real-Time Fraud Detection API",
        "status": "LIVE",
        "docs_url": "/docs",
        "webhook_endpoint": "/webhook/razorpay",
        "recent_alerts": "/recent"
    }


# ---------- DIRECT API SCORING ----------
@app.post("/score")
def score_transaction(tx: Transaction):
    return evaluate_transaction(tx, source="direct_api")


# ---------- LIVE RAZORPAY WEBHOOK ENDPOINT ----------
@app.post("/webhook/razorpay")
async def razorpay_webhook(request: Request):
    raw_body = await request.body()
    secret = os.getenv("RAZORPAY_WEBHOOK_SECRET", "")
    signature = request.headers.get("X-Razorpay-Signature", "")
    signature_verified = False

    # Agar Render mein RAZORPAY_WEBHOOK_SECRET set hai, toh real HMAC SHA-256 verify karega
    if secret:
        expected_sig = hmac.new(
            secret.encode("utf-8"),
            raw_body,
            hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected_sig, signature):
            raise HTTPException(status_code=401, detail="Invalid Razorpay webhook signature")
        signature_verified = True

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    event_type = payload.get("event", "payment.captured")
    entity = payload.get("payload", {}).get("payment", {}).get("entity", {})

    # Razorpay amount paise mein bhejta hai (e.g. 50000 paise = ₹500)
    amount_inr = round(float(entity.get("amount", 0)) / 100.0, 2)
    sender = entity.get("vpa") or entity.get("email") or entity.get("contact") or "razorpay_payer@upi"
    notes = entity.get("notes") or {}
    receiver = notes.get("merchant_upi") if isinstance(notes, dict) and notes.get("merchant_upi") else "merchant_store@upi"
    device_id = entity.get("contact") or entity.get("email") or entity.get("method", "razorpay_checkout")
    payment_id = entity.get("id", f"pay_{int(time.time())}")

    tx = Transaction(
        sender=str(sender),
        receiver=str(receiver),
        amount=amount_inr,
        device_id=str(device_id)
    )

    result = evaluate_transaction(tx, source=f"razorpay:{event_type}", payment_id=payment_id)
    result["signature_verified"] = signature_verified
    return {"status": "received", "fraud_check": result}


# ---------- LIVE MONITORING ENDPOINTS ----------
@app.get("/recent")
def get_recent_events():
    return {"count": len(recent_events), "events": list(recent_events)}


@app.post("/freeze-ring/{account_id}")
def freeze_ring(account_id: str):
    start_time = time.perf_counter()
    visited = set()
    queue = deque([account_id])

    while queue:
        curr = queue.popleft()
        if curr not in visited:
            visited.add(curr)
            frozen_accounts.add(curr)
            for nxt in graph_adj[curr]:
                if nxt not in visited and node_risk[nxt] >= 35.0:
                    queue.append(nxt)

    latency_ms = round((time.perf_counter() - start_time) * 1000, 3)
    return {
        "status": "RING_FROZEN",
        "root_account": account_id,
        "frozen_count": len(visited),
        "frozen_accounts": list(visited),
        "latency_ms": latency_ms
    }


@app.get("/stats")
def get_stats():
    lat_list = sorted(latencies)
    avg_lat = round(sum(lat_list) / len(lat_list), 3) if lat_list else 0.0
    p99_lat = lat_list[int(len(lat_list) * 0.99)] if lat_list else 0.0
    return {
        **stats,
        "frozen_accounts_count": len(frozen_accounts),
        "avg_latency_ms": avg_lat,
        "p99_latency_ms": p99_lat,
        "sla_passed": p99_lat < 100
    }


@app.get("/graph")
def get_graph():
    nodes = [
        {"id": acc, "risk": round(node_risk[acc], 1), "frozen": acc in frozen_accounts}
        for acc in graph_adj.keys()
    ]
    return {"nodes": nodes, "edges": list(edges_log)}


@app.post("/reset")
def reset_engine():
    tx_timestamps.clear()
    device_accounts.clear()
    receiver_fan_in.clear()
    pair_history.clear()
    graph_adj.clear()
    node_risk.clear()
    frozen_accounts.clear()
    edges_log.clear()
    recent_events.clear()
    latencies.clear()
    stats.update({"total": 0, "approved": 0, "flagged": 0, "blocked": 0, "amount_saved": 0.0})
    return {"status": "Engine reset successfully"}
