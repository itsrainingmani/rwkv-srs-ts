"""Generate pinned deterministic rwkv_srs native baselines (oracle or fast, single-threaded)."""
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from rwkv_srs import PredictionBatch, RWKV_SRS

MODEL = Path(os.environ.get("RWKV_MODEL", "models/model.safetensors"))


def make_workload(cards: int, count: int):
    last = {}
    rows = []
    for i in range(count):
        cid = ((i * 37) % cards) + 1
        day = i // max(cards, 20)
        at = day * 86400 + (i % max(cards, 20)) * 59
        prior = last.get(cid)
        rows.append(
            {
                "review_id": 1700000000000 + int(at * 1000),
                "card_id": cid,
                "note_id": (cid + 1) // 2,
                "deck_id": 1 + (cid % 3),
                "preset_id": 1,
                "day_offset": day,
                "elapsed_days": day - prior[0] if prior else -1,
                "elapsed_seconds": at - prior[1] if prior else -1,
                "rating": [3, 3, 1, 2, 4, 3, 3][i % 7],
                "duration": 1500 + (i * 379) % 10000,
                "state": 0 if prior is None else 2,
            }
        )
        last[cid] = (day, at)
    now = (count // max(cards, 20)) * 86400 + 40000
    queries = [
        {
            "review_id": 1700000000000 + now * 1000,
            "card_id": c,
            "note_id": (c + 1) // 2,
            "deck_id": 1 + (c % 3),
            "preset_id": 1,
            "day_offset": now // 86400,
            "elapsed_days": (now // 86400) - last[c][0] if c in last else -1,
            "elapsed_seconds": now - last[c][1] if c in last else -1,
        }
        for c in range(1, cards + 1)
    ]
    return rows, queries


def stats_ms(samples_s):
    ms = sorted(v * 1000.0 for v in samples_s)
    return {
        "medianMs": round(statistics.median(ms), 3),
        "p95Ms": round(ms[min(len(ms) - 1, int(len(ms) * 0.95))], 3),
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "oracle"
    out_path = Path(sys.argv[2])
    fixture_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    cases = {}
    for cards, count in [(100, 300), (1000, 1000)]:
        rows, queries = make_workload(cards, count)
        t0 = time.perf_counter()
        r = RWKV_SRS(model=MODEL, cpu_mode=mode)
        load_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        r.process_many(rows, mode=mode, return_curves=False, num_threads=1)
        replay_ms = (time.perf_counter() - t1) * 1000.0

        # Warmup
        predictions = r.predict_many(queries, mode=mode, num_threads=1)
        batch = PredictionBatch(queries)
        r.predict_many(batch, mode=mode, num_threads=1)

        rank_times = []
        for _ in range(7):
            s = time.perf_counter()
            r.predict_many(queries, mode=mode, num_threads=1)
            rank_times.append(time.perf_counter() - s)

        packed_times = []
        for _ in range(7):
            s = time.perf_counter()
            r.predict_many(batch, mode=mode, num_threads=1)
            packed_times.append(time.perf_counter() - s)

        single_times = []
        for _ in range(25):
            s = time.perf_counter()
            r.predict(queries[0], num_threads=1)
            single_times.append(time.perf_counter() - s)

        state_info = r.state_storage_info()
        r.close()

        rank_stats = stats_ms(rank_times)
        packed_stats = stats_ms(packed_times)
        single_stats = stats_ms(single_times)
        cases[str(cards)] = {
            "cards": cards,
            "reviews": count,
            "mode": mode,
            "loadMs": round(load_ms, 2),
            "replayMs": round(replay_ms, 2),
            "rankMedianMs": rank_stats["medianMs"],
            "rankP95Ms": rank_stats["p95Ms"],
            "packedRankMedianMs": packed_stats["medianMs"],
            "singleMedianMs": single_stats["medianMs"],
            "stateBytes": state_info.get("total_bytes") if isinstance(state_info, dict) else None,
            "predictions": predictions,
        }
        if fixture_path and cards == 100 and mode == "oracle":
            fixture_path.parent.mkdir(parents=True, exist_ok=True)
            fixture_path.write_text(
                json.dumps(
                    {
                        "modelSha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                        "runtime": "rwkv-srs oracle",
                        "cards": cards,
                        "reviews": count,
                        "predictions": predictions,
                    },
                    indent=2,
                )
                + "\n"
            )

    out_path.write_text(
        json.dumps(
            {
                "mode": mode,
                "python": platform.python_version(),
                "machine": platform.machine(),
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Wrote {mode} baseline to {out_path}")


if __name__ == "__main__":
    main()
