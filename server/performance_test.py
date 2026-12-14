#!/usr/bin/env python3
"""
AgriGPT performance benchmark
--------------------------------
Place this file in the project root (next to api/ and rag/).

Install:
    pip install requests psutil

Optional local FAISS/RAG benchmark dependencies:
    pip install sentence-transformers faiss-cpu numpy

Run:
    python performance_test.py
    python performance_test.py --include-chat
    python performance_test.py --include-chat --requests 20 --concurrency 4

Optional environment variables:
    AGRIGPT_BASE_URL       default: http://127.0.0.1:8000
    AGRIGPT_CITY           default: Pune
    AGRIGPT_COMMODITY      default: onion
    AGRIGPT_STATE          default: Maharashtra
    AGRIGPT_DISTRICT       optional
    AGRIGPT_LOGIN_EMAIL    optional; enables login timing
    AGRIGPT_LOGIN_PASSWORD optional; enables login timing
    AGRIGPT_CHAT_QUERY     default: ऊस पिकाला पाणी कधी द्यावे?
    AGRIGPT_INCLUDE_CHAT   set to 1 to enable the expensive /chat test

Notes:
- API tests measure end-to-end HTTP time from this machine.
- /chat invokes model generation and can use substantial GPU memory/time.
- Login is only tested when credentials are supplied; this avoids creating
  users or changing the database.
- FAISS timing loads the embedding model/index separately and measures both
  embedding + vector search. It does not load Gemma.
- A 2xx/3xx response is PASS; a reachable endpoint returning 4xx/5xx is FAIL.
- External APIs may be slow or unavailable; their timings include network time.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

try:
    import psutil
except ImportError:
    psutil = None


PROJECT_ROOT = Path(__file__).resolve().parent
BASE_URL = os.getenv("AGRIGPT_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
CITY = os.getenv("AGRIGPT_CITY", "Pune")
COMMODITY = os.getenv("AGRIGPT_COMMODITY", "onion")
STATE = os.getenv("AGRIGPT_STATE", "Maharashtra")
DISTRICT = os.getenv("AGRIGPT_DISTRICT", "").strip()
CHAT_QUERY = os.getenv("AGRIGPT_CHAT_QUERY", "ऊस पिकाला पाणी कधी द्यावे?")
TIMEOUT = float(os.getenv("AGRIGPT_TIMEOUT", "120"))

RESULTS: list[dict[str, Any]] = []


def add_result(
    name: str, seconds: float | None, status: str, detail: str = "",
    value_text: str | None = None
) -> None:
    RESULTS.append({
        "Metric": name,
        "Value": value_text if value_text is not None else (
            f"{seconds * 1000:.2f} ms" if seconds is not None else "N/A"
        ),
        "Status": status,
        "Details": detail[:180],
        "Seconds": seconds,
    })


def timed_request(
    name: str,
    method: str,
    path: str,
    *,
    json_body: dict | None = None,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: float = TIMEOUT,
) -> tuple[float | None, requests.Response | None]:
    url = f"{BASE_URL}{path}"
    start = time.perf_counter()
    try:
        response = requests.request(
            method, url, json=json_body, params=params,
            headers=headers, timeout=timeout
        )
        elapsed = time.perf_counter() - start
        ok = 200 <= response.status_code < 400
        detail = f"HTTP {response.status_code}"
        if not ok:
            try:
                body = response.text.replace("\n", " ")[:130]
                detail += f" | {body}"
            except Exception:
                pass
        add_result(name, elapsed, "PASS" if ok else "FAIL", detail)
        return elapsed, response
    except requests.RequestException as exc:
        elapsed = time.perf_counter() - start
        add_result(name, elapsed, "FAIL", f"{type(exc).__name__}: {exc}")
        return elapsed, None


def benchmark_api(include_chat: bool) -> None:
    print("\n[1/4] HTTP endpoint tests")
    timed_request("Root endpoint", "GET", "/")
    timed_request("Health endpoint", "GET", "/health")

    timed_request(
        "Weather API endpoint", "POST", "/weather",
        json_body={"city": CITY, "country_code": "IN"}
    )

    market_body = {"commodity": COMMODITY, "state": STATE}
    if DISTRICT:
        market_body["district"] = DISTRICT
    timed_request("Government market endpoint", "POST", "/market-prices", json_body=market_body)

    mandi_params = {"commodity": COMMODITY, "state": STATE.lower()}
    if DISTRICT:
        mandi_params["district"] = DISTRICT
    timed_request("Live mandi endpoint", "GET", "/market-prices/live", params=mandi_params)

    email = os.getenv("AGRIGPT_LOGIN_EMAIL", "").strip()
    password = os.getenv("AGRIGPT_LOGIN_PASSWORD", "")
    if email and password:
        _, login_response = timed_request(
            "Authentication login", "POST", "/auth/login",
            json_body={"email": email, "password": password}
        )
        if login_response is not None and login_response.ok:
            try:
                token = login_response.json().get("access_token")
            except ValueError:
                token = None
            if token:
                timed_request(
                    "Authentication /me", "GET", "/auth/me",
                    headers={"Authorization": f"Bearer {token}"}
                )
    else:
        add_result("Authentication login", None, "SKIP",
                   "Set AGRIGPT_LOGIN_EMAIL and AGRIGPT_LOGIN_PASSWORD to test with an existing account")

    if include_chat:
        print("  Running /chat test (this invokes Gemma generation and may take time)...")
        timed_request(
            "Full AI chat response", "POST", "/chat",
            json_body={"query": CHAT_QUERY},
            timeout=max(TIMEOUT, 300)
        )
    else:
        add_result("Full AI chat response", None, "SKIP",
                   "Run with --include-chat; this invokes the 12B model")


def benchmark_faiss() -> None:
    print("\n[2/4] Local FAISS + embedding benchmark")
    index_file = PROJECT_ROOT / "rag" / "faiss.index"
    chunks_file = PROJECT_ROOT / "rag" / "chunks.json"

    if not index_file.is_file() or not chunks_file.is_file():
        add_result("FAISS retrieval", None, "SKIP",
                   f"Expected {index_file} and {chunks_file}")
        return

    try:
        import faiss
        import numpy as np
        from sentence_transformers import SentenceTransformer

        model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        start_load = time.perf_counter()
        embedder = SentenceTransformer(model_name)
        load_time = time.perf_counter() - start_load
        add_result("Embedding model load (cold)", load_time, "PASS", model_name)

        index = faiss.read_index(str(index_file))
        with chunks_file.open("r", encoding="utf-8") as handle:
            chunks = __import__("json").load(handle)

        if index.ntotal != len(chunks):
            add_result("FAISS retrieval", None, "FAIL",
                       f"Index vectors={index.ntotal}, chunks={len(chunks)}")
            return

        query = CHAT_QUERY
        timings = []
        for _ in range(5):
            start = time.perf_counter()
            vector = embedder.encode(
                [query], normalize_embeddings=True, convert_to_numpy=True
            )
            vector = np.asarray(vector, dtype=np.float32)
            index.search(vector, 5)
            timings.append(time.perf_counter() - start)

        add_result(
            "FAISS + embedding retrieval (avg of 5)",
            statistics.mean(timings), "PASS",
            f"vectors={index.ntotal}; top_k=5; includes query embedding"
        )
        add_result(
            "FAISS + embedding retrieval (best)",
            min(timings), "PASS", "best of 5 runs"
        )
    except ImportError as exc:
        add_result("FAISS retrieval", None, "SKIP",
                   f"Install optional dependencies: {exc}")
    except Exception as exc:
        add_result("FAISS retrieval", None, "FAIL",
                   f"{type(exc).__name__}: {exc}")


def benchmark_system() -> None:
    print("\n[3/4] System and backend process resource snapshot")
    if psutil is None:
        add_result("CPU utilization", None, "SKIP", "Install psutil")
        add_result("System RAM utilization", None, "SKIP", "Install psutil")
        add_result("Backend process memory", None, "SKIP", "Install psutil")
        add_result("Disk utilization", None, "SKIP", "Install psutil")
        return

    try:
        cpu = psutil.cpu_percent(interval=1)
        vm = psutil.virtual_memory()
        add_result("CPU utilization (1s sample)", None, "INFO",
                   f"System CPU utilization={cpu:.1f}%", value_text=f"{cpu:.1f}%")
        add_result("System RAM utilization", None, "INFO",
                   f"{vm.used / (1024**3):.2f} GB used of {vm.total / (1024**3):.2f} GB",
                   value_text=f"{vm.percent:.1f}%")

        # Try to identify the local process listening on the API port.
        from urllib.parse import urlparse
        port = urlparse(BASE_URL).port or (443 if BASE_URL.startswith("https") else 80)
        backend_processes = set()
        for connection in psutil.net_connections(kind="inet"):
            if connection.status == psutil.CONN_LISTEN and connection.laddr and connection.laddr.port == port:
                if connection.pid:
                    backend_processes.add(connection.pid)

        if backend_processes:
            for pid in sorted(backend_processes):
                try:
                    proc = psutil.Process(pid)
                    rss_mb = proc.memory_info().rss / (1024 ** 2)
                    add_result("Backend process memory", None, "INFO",
                               f"PID={pid}; process={proc.name()}; RSS={rss_mb:.1f} MB",
                               value_text=f"{rss_mb:.1f} MB")
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    add_result("Backend process memory", None, "WARN",
                               f"Could not read PID {pid}; permission/process changed")
        else:
            add_result("Backend process memory", None, "SKIP",
                       f"No local listener PID found on port {port}; remote backend memory cannot be read")

        disk = psutil.disk_usage(str(PROJECT_ROOT.anchor or "/"))
        add_result("Disk utilization", None, "INFO",
                   f"Disk used={disk.used / (1024**3):.1f} GB of {disk.total / (1024**3):.1f} GB",
                   value_text=f"{disk.percent:.1f}%")
    except Exception as exc:
        add_result("System metrics", None, "FAIL", str(exc))

    try:
        import subprocess
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
        add_result("GPU status", None, "INFO", output or "No GPU data", value_text="Detected")
    except Exception:
        add_result("GPU status", None, "SKIP", "nvidia-smi unavailable")


def benchmark_throughput(requests_count: int, concurrency: int) -> None:
    print("\n[4/4] Lightweight API throughput test (/health)")
    if requests_count <= 0:
        return

    def one_request(_: int) -> tuple[float | None, int | None]:
        start = time.perf_counter()
        try:
            r = requests.get(f"{BASE_URL}/health", timeout=30)
            return time.perf_counter() - start, r.status_code
        except requests.RequestException:
            return time.perf_counter() - start, None

    start_all = time.perf_counter()
    samples: list[float] = []
    failures = 0
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(one_request, i) for i in range(requests_count)]
        for future in as_completed(futures):
            elapsed, code = future.result()
            if elapsed is not None:
                samples.append(elapsed)
            if code is None or not 200 <= code < 400:
                failures += 1

    total = time.perf_counter() - start_all
    rps = len(samples) / total if total else 0
    add_result("Health throughput", None, "PASS" if failures == 0 else "WARN",
               f"{rps:.2f} requests/sec; {len(samples)-failures}/{requests_count} successful; concurrency={concurrency}")
    if samples:
        add_result("Health latency average", statistics.mean(samples), "INFO", f"n={len(samples)}")
        add_result("Health latency p95", sorted(samples)[min(len(samples)-1, int(0.95 * len(samples)))], "INFO", f"n={len(samples)}")


def print_report() -> None:
    print("\n" + "=" * 104)
    print("                         AGRIGPT PERFORMANCE REPORT")
    print("=" * 104)
    headers = ("METRIC", "VALUE", "STATUS", "DETAILS")
    rows = []
    for item in RESULTS:
        rows.append((
            item["Metric"],
            item["Value"],
            item["Status"],
            item["Details"]
        ))
    widths = [30, 15, 9, 44]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    print(line)
    print("| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |")
    print(line)
    for row in rows:
        cells = []
        for value, width in zip(row, widths):
            value = str(value).replace("\n", " ")
            cells.append((value[:width-1] + "…") if len(value) > width else value.ljust(width))
        print("| " + " | ".join(cells) + " |")
    print(line)

    csv_path = PROJECT_ROOT / f"agrigpt_performance_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Metric", "Value", "Status", "Details"])
        writer.writeheader()
        for item in RESULTS:
            writer.writerow({k: item[k] for k in ("Metric", "Value", "Status", "Details")})

    print(f"\nCSV report saved: {csv_path}")
    print("Note: INFO/SKIP are informational; external API times depend on internet/API load.")
    print("=" * 104)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the AgriGPT FastAPI backend.")
    parser.add_argument("--include-chat", action="store_true",
                        help="Call /chat and measure the complete Gemma + RAG response (slow/GPU intensive).")
    parser.add_argument("--requests", type=int, default=10,
                        help="Number of /health requests for throughput (default: 10).")
    parser.add_argument("--concurrency", type=int, default=2,
                        help="Concurrent /health requests (default: 2).")
    args = parser.parse_args()

    if os.getenv("AGRIGPT_INCLUDE_CHAT") == "1":
        args.include_chat = True

    print("=" * 72)
    print("AgriGPT performance test")
    print(f"Backend: {BASE_URL}")
    print(f"Started: {datetime.now().astimezone().isoformat(timespec='seconds')}")
    print("=" * 72)

    benchmark_api(args.include_chat)
    benchmark_faiss()
    benchmark_system()
    benchmark_throughput(args.requests, args.concurrency)
    print_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
