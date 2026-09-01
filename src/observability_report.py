import json
import os
import statistics


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

LOG_FILE = os.path.join(
    BASE_DIR,
    "rag_traces.jsonl"
)


def percentile(values, percent):
    if not values:
        return 0.0

    values = sorted(values)

    index = (len(values) - 1) * percent / 100

    lower = int(index)
    upper = min(lower + 1, len(values) - 1)

    weight = index - lower

    return (
        values[lower] * (1 - weight)
        + values[upper] * weight
    )


def load_traces():
    if not os.path.exists(LOG_FILE):
        return []

    traces = []

    with open(LOG_FILE, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            try:
                traces.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return traces


def generate_report():
    traces = load_traces()

    if not traces:
        print("No traces found.")
        return

    # ---------------------------------------------------------
    # REQUESTS
    # ---------------------------------------------------------

    total_requests = len(traces)

    successful = [
        trace for trace in traces
        if trace.get("status") == "success"
    ]

    rejected = [
        trace for trace in traces
        if trace.get("status") == "rejected"
    ]

    cached = [
        trace for trace in traces
        if trace.get("status") == "cached"
    ]

    failed = [
        trace for trace in traces
        if trace.get("status") == "failed"
    ]

    # ---------------------------------------------------------
    # LATENCY
    # ---------------------------------------------------------

    latencies = [
        trace["latency_seconds"]
        for trace in traces
        if "latency_seconds" in trace
    ]

    average_latency = (
        statistics.mean(latencies)
        if latencies else 0.0
    )

    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    p99 = percentile(latencies, 99)

    # ---------------------------------------------------------
    # TOKENS
    # ---------------------------------------------------------

    token_traces = [
        trace
        for trace in traces
        if "token_usage" in trace
    ]

    input_tokens = [
        trace["token_usage"].get("input_tokens", 0)
        for trace in token_traces
    ]

    output_tokens = [
        trace["token_usage"].get("output_tokens", 0)
        for trace in token_traces
    ]

    total_tokens = [
        trace["token_usage"].get("total_tokens", 0)
        for trace in token_traces
    ]

    avg_input_tokens = (
        statistics.mean(input_tokens)
        if input_tokens else 0
    )

    avg_output_tokens = (
        statistics.mean(output_tokens)
        if output_tokens else 0
    )

    avg_total_tokens = (
        statistics.mean(total_tokens)
        if total_tokens else 0
    )

    # ---------------------------------------------------------
    # COST
    # ---------------------------------------------------------

    costs = [
        trace["estimated_cost_usd"]
        for trace in traces
        if "estimated_cost_usd" in trace
    ]

    total_cost = sum(costs)

    average_cost = (
        statistics.mean(costs)
        if costs else 0.0
    )

    # ---------------------------------------------------------
    # CITATION QUALITY
    # ---------------------------------------------------------

    answerable_traces = [
        trace
        for trace in traces
        if trace.get("answerable") is True
    ]

    citation_valid_count = sum(
        1
        for trace in answerable_traces
        if trace.get("citation_valid") is True
    )

    citation_valid_rate = (
        citation_valid_count
        / len(answerable_traces)
        * 100
        if answerable_traces
        else 0.0
    )

    # ---------------------------------------------------------
    # CACHE
    # Only traces created after cache tracking was added
    # ---------------------------------------------------------

    traces_with_cache_data = [
        trace
        for trace in traces
        if "cache_hit" in trace
    ]

    cache_hits = sum(
        1
        for trace in traces_with_cache_data
        if trace.get("cache_hit") is True
    )

    cache_misses = sum(
        1
        for trace in traces_with_cache_data
        if trace.get("cache_hit") is False
    )

    cache_hit_rate = (
        cache_hits
        / len(traces_with_cache_data)
        * 100
        if traces_with_cache_data
        else 0.0
    )

    failure_rate = (
        len(failed)
        / total_requests
        * 100
        if total_requests
        else 0.0
    )

    # ---------------------------------------------------------
    # REPORT
    # ---------------------------------------------------------

    print("\n" + "=" * 60)
    print("RAG OBSERVABILITY REPORT")
    print("=" * 60)

    print("\nREQUESTS")
    print(f"Total requests:           {total_requests}")
    print(f"Successful:               {len(successful)}")
    print(f"Rejected:                 {len(rejected)}")
    print(f"Cached:                   {len(cached)}")
    print(f"Failed:                   {len(failed)}")
    print(f"Failure rate:             {failure_rate:.2f}%")

    print("\nLATENCY")
    print(f"Average latency:          {average_latency:.4f} s")
    print(f"P50 latency:              {p50:.4f} s")
    print(f"P95 latency:              {p95:.4f} s")
    print(f"P99 latency:              {p99:.4f} s")

    print("\nTOKENS")
    print(f"Requests with token data: {len(token_traces)}")
    print(f"Average input tokens:     {avg_input_tokens:.2f}")
    print(f"Average output tokens:    {avg_output_tokens:.2f}")
    print(f"Average total tokens:     {avg_total_tokens:.2f}")

    print("\nCOST")
    print(f"Requests with cost data:  {len(costs)}")
    print(f"Total estimated cost:     ${total_cost:.8f}")
    print(f"Average cost/request:     ${average_cost:.8f}")

    print("\nQUALITY")
    print(f"Citation valid rate:      {citation_valid_rate:.2f}%")

    print("\nCACHE")
    print(
        f"Requests with cache data: {len(traces_with_cache_data)}"
    )
    print(f"Cache hits:               {cache_hits}")
    print(f"Cache misses:             {cache_misses}")
    print(f"Cache hit rate:           {cache_hit_rate:.2f}%")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    generate_report()