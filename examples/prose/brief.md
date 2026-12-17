# Problem
Tune a worker pool for my image processing service.
Choose 1 to 16 workers and
a queue depth from 8 to 128 in increments of 8. We currently use four workers
and a queue depth of 32. Keep at least two queue slots per worker. Minimize
p95 latency in milliseconds over a fixed trace. I can afford 12 trials.
