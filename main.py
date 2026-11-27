from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from collections import defaultdict, deque
import time

app = FastAPI(
    title="Zero Sus — Real-Time UPI Fraud Detection API",
    description="Sub-100ms Streaming Graph Anomaly & Cash-Out Ring Detection Engine",
    version="1.0.0"
)

# Frontend (zero_sus.html) ko backend se connect karne ki permission
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- IN-MEMORY GRAPH & STATE (RAM mein < 1ms access) ----------
tx_timestamps = defaultdict(deque)      # Velocity tracking (60s window)
device_accounts = defaultdict(set)      # Synthetic ID tracking (device -> accounts)
receiver_fan_in = defaultdict(deque)    # Mule Cash-Out Ring tracking (60s window)
pair_history = defaultdict(deque)       # Suspicious pairing / ping-pong tracking
graph_adj = defaultdict(set)            # Live Transaction Graph (Adjacency List)
node_risk = defaultdict(float)          # GNN-style risk propagation state
frozen_accounts = set()                 # Locked fraud ring accounts
edges_log = deque(maxlen=200)           # Recent edges for visualization
latencies = deque(maxlen=1000)          # Latency metrics for Avg / p99

stats = {"total": 0, "approved": 0, "flagged": 0, "blocked": 0, "amount_saved": 0.0}

# ---------- INPUT DATA MODEL ----------
class Transaction(BaseModel):
    sender: str
    receiver: str
    amount: float
    device_id: str = "dev_default"


# ---------- CORE < 100ms SCORING ENGINE ----------
@app.post("/score")
def score_transaction(tx: Transaction):
    start_time = time.perf_counter()
    now = time.time()
    reasons = []
    self_risk = 0.0

    # 0. Check agar account pehle se frozen fraud ring ka hissa hai
    if tx.sender in frozen_accounts or tx.receiver in frozen_accounts:
        latency_ms = round((time.perf_counter() - start_time) * 1000, 3)
        stats["total"] += 1
        stats["blocked"] += 1
        stats["amount_saved"] += tx.amount
        latencies.append(latency_ms)
        return {
            "decision": "BLOCK",
            "risk_score": 100.0,
            "latency_ms": latency_ms,
            "sla_under_100ms": latency_ms < 100,
            "reasons": ["Account already frozen as part of a detected fraud ring"],
            "gnn_breakdown": {"self_risk": 100.0, "neighbor_avg_risk": 100.0}
        }

    # --- TIER 1: RULE-BASED VALIDATOR (Basic Goal) ---
    # 1. Rapid Velocity Check (pichle 60 seconds mein transfers)
    sender_q = tx_timestamps[tx.sender]
    sender_q.append(now)
    while sender_q and now - sender_q[0] > 60:
        sender_q.popleft()

    if len(sender_q) >= 5:
        self_risk += 45.0
        reasons.append(f"Velocity Burst: {len(sender_q)} transfers in 60s")

    # 2. Suspicious Account Pairing (high amount to new receiver or rapid repeats)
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

    # --- TIER 2: STREAMING GRAPH & GNN RING DETECTION (Advanced Goal) ---
    # Live graph update karein
    graph_adj[tx.sender].add(tx.receiver)
    graph_adj[tx.receiver].add(tx.sender)
    device_accounts[tx.device_id].add(tx.sender)

    # 3. Synthetic Identity Cluster (1 device se 3+ alag accounts)
    shared_count = len(device_accounts[tx.device_id])
    if shared_count >= 3:
        self_risk += 45.0
        reasons.append(f"Synthetic ID Cluster: {shared_count} accounts share {tx.device_id}")

    # 4. Cash-Out Mule Ring (Fan-In: kai bots ek receiver mein paisa bhej rahe hain)
    fan_in_q = receiver_fan_in[tx.receiver]
    fan_in_q.append((now, tx.sender))
    while fan_in_q and now - fan_in_q[0][0] > 60:
        fan_in_q.popleft()

    unique_senders = {s for _, s in fan_in_q}
    if len(unique_senders) >= 4:
        self_risk += 55.0
        reasons.append(f"Cash-Out Mule Ring: {len(unique_senders)} unique accounts funneling into {tx.receiver}")

    self_risk = min(self_risk, 100.0)

    # 5. GNN-Style Neighborhood Risk Propagation (Message Passing)
    # Risk(u) = 0.65 * SelfRisk(u) + 0.35 * Mean(NeighborRisk)
    neighbors = graph_adj[tx.sender].union(graph_adj[tx.receiver])
    neighbor_risks = [node_risk[n] for n in neighbors if n not in (tx.sender, tx.receiver)]
    neighbor_avg = sum(neighbor_risks) / len(neighbor_risks) if neighbor_risks else 0.0

    final_risk = round(min(100.0, 0.65 * self_risk + 0.35 * neighbor_avg), 1)
    if neighbor_avg >= 40.0 and not any("GNN" in r for r in reasons):
        reasons.append(f"GNN Ring Propagation: Connected to high-risk cluster (avg {neighbor_avg:.1f})")

    # Node risks update karein
    node_risk[tx.sender] = max(node_risk[tx.sender] * 0.8, final_risk)
    node_risk[tx.receiver] = max(node_risk[tx.receiver] * 0.8, final_risk)

    # 3-Tier Decision Routing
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

    return {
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


# ---------- BFS SE POORA FRAUD RING FREEZE KAREIN ----------
@app.post("/freeze-ring/{account_id}")
def freeze_ring(account_id: str):
    start_time = time.perf_counter()
    visited = set()
    queue = deque([account_id])

    # Breadth-First Search (BFS) se saare connected ring members pakdein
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


# ---------- LIVE STATS & GRAPH ENDPOINTS ----------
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
    latencies.clear()
    stats.update({"total": 0, "approved": 0, "flagged": 0, "blocked": 0, "amount_saved": 0.0})
    return {"status": "Engine reset successfully"}
