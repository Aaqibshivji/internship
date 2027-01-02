# Load test: 1,000 requests, 100 concurrent (local laptop)

| Workers | Errors | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---|---|---|
| 1 | 0 | 1728.9 | 4215.3 | 5426.5 |
| 4 | 0 | 692.7 | 2167.8 | 3671.2 |

The load generator and API ran on the same machine.