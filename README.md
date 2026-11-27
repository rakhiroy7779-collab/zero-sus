# 🛡️ Zero Sus — Real-Time UPI Fraud Detection Engine (SW-05)

**Zero Sus** is a sub-100ms real-time fraud detection engine built to catch **synthetic identity clusters** and **coordinated bot cash-out rings** in UPI and instant payment networks.

🔗 **Live Interactive Demo:** https://rakhiroy7779-collab.github.io/zero-sus/

## 🚨 The Problem
Modern UPI fraudsters split stolen funds into small transactions across fake (synthetic) accounts and funnel them into central mule accounts. Traditional single-transaction rule checks miss these coordinated networks.

## ⚡ Key Features
* **Sub-100ms Scoring SLA:** In-memory processing with live Avg & p99 latency tracking.
* **Tier 1 (Rule-Based Validator):** Instantly flags rapid velocity bursts and suspicious account pairings.
* **Tier 2 (Streaming Graph & GNN Risk Propagation):** Detects shared-device synthetic ID clusters and multi-bot cash-out mule rings using neighborhood message passing:
  `Risk(u) = α · SelfRisk(u) + (1 - α) · Mean(NeighborRisk)`
* **1-Click Ring Freeze:** BFS graph traversal to lock every connected account in a detected fraud ring.
* **Live SOC Dashboard & Attack Simulator:** Interactive 60fps network graph, custom TX tester, CSV batch testing, and AWS scalability architecture view.

## 🛠️ Tech Stack & Scalability
* **Frontend Prototype:** HTML5 Canvas, CSS3, Vanilla ES6 JavaScript (zero-dependency, offline-ready)
* **Backend API:** Python, FastAPI (`main.py` — in-memory streaming graph + `/score`, `/freeze-ring`, `/stats`)
* **Production Cloud Architecture:** Amazon Kinesis (Ingest) → Amazon Neptune (Graph Engine) → Amazon OpenSearch (Alerts & Audit)
