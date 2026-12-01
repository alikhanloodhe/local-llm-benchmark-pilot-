"""Fixes 3 and 5: memory attribution, isolation, warm-up, randomized blocks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.benchmark import create_benchmark_charts, run_latency_benchmark, write_benchmark_csv
from app.runtime import GenerationConfig
from tests.fakes import FakeOllama


def test_benchmark_records_model_memory_and_no_cold_loads() -> None:
    client = FakeOllama()
    results = run_latency_benchmark(client=client, models=["good:3b"], limit_prompts=2, repeat=1)
    assert len(results) == 2
    for result in results:
        assert result.model_resident_mb == round(3_000_000_000 / 1024 / 1024, 1)   # from /api/ps, not system RAM
        assert result.cold_load is False                                           # warm-up absorbed the load
        assert result.tokens_per_second == 100.0                                  # eval_count / eval_duration
        assert result.time_to_first_token_s is not None
        assert result.truncated is False


def test_without_warmup_first_request_is_flagged_cold() -> None:
    results = run_latency_benchmark(client=FakeOllama(), models=["good:3b"], limit_prompts=2, warmup=False, shuffle=False)
    assert [r.cold_load for r in results] == [True, False]


def test_models_are_isolated_and_order_is_randomized_per_repeat() -> None:
    client = FakeOllama()
    results = run_latency_benchmark(client=client, models=["good:3b", "weak:7b"], limit_prompts=3, repeat=4)
    assert client.unload_calls == 4 * 2 + 1                  # before every block, and once at the end
    first_models = {r.run: r.model_name for r in results if r.block_position == 1}
    assert len(set(first_models.values())) == 2              # both models get to go first at some point
    assert {r.seed for r in results} == {1234, 1235, 1236, 1237}


def test_generation_settings_are_sent_to_ollama() -> None:
    client = FakeOllama()
    run_latency_benchmark(client=client, models=["good:3b"], limit_prompts=1, config=GenerationConfig(num_ctx=2048, num_predict=99, seed=7))
    streamed = [call for call in client.calls if call.get("stream")]
    assert streamed[0]["options"] == {"num_ctx": 2048, "num_predict": 99, "seed": 7}


def test_csv_and_charts(tmp_path: Path) -> None:
    results = run_latency_benchmark(client=FakeOllama(), models=["good:3b", "weak:7b"], limit_prompts=3, repeat=2)
    csv_path = tmp_path / "bench.csv"
    write_benchmark_csv(results, csv_path)
    charts = create_benchmark_charts(csv_path, tmp_path / "charts", model_order=["good:3b", "weak:7b"])
    assert len(pd.read_csv(csv_path)) == 12
    assert {c.name for c in charts} == {
        "decode_tokens_per_second.png", "time_to_first_token.png", "total_latency.png", "model_resident_memory.png",
    }
