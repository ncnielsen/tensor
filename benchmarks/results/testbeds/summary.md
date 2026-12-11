## puncture

### robust-stability

| ρ | last finite output, t | status | H∞ t=10 | H∞ t=100 | H∞ t=1000 | error t=10 | error t=100 | error t=1000 |
|---|---|---|---|---|---|---|---|---|
| 4 | 1000 | ok | 1.93e-07 | 3.15e-08 | 6.74e-10 | 1.36e-10 | 2.85e-10 | 1.98e-09 |
Growth: ρ = 4: H∞ ×0.00 from t = 10 to 1000

## spec

### robust-stability

| ρ | last finite output, t | status | H∞ t=10 | H∞ t=100 | H∞ t=1000 | error t=10 | error t=100 | error t=1000 |
|---|---|---|---|---|---|---|---|---|
| 2 | 1000 | ok | 2.74e-07 | 8.92e-08 | 4.20e-08 | 2.11e-10 | 1.97e-09 | 2.39e-07 |
| 4 | 1000 | ok | 2.57e-07 | 7.45e-08 | 2.05e-08 | 5.58e-11 | 3.95e-10 | 4.63e-08 |

Convergence factors (16 = 4th order): ρ 2→4, t = 10: error ratio 3.8, H∞ ratio 1.1; ρ 2→4, t = 100: error ratio 5.0, H∞ ratio 1.2; ρ 2→4, t = 1000: error ratio 5.2, H∞ ratio 2.1

Growth: ρ = 2: H∞ ×0.15 from t = 10 to 1000; ρ = 4: H∞ ×0.08 from t = 10 to 1000

### linear-wave

| ρ | last finite output, t | status | H∞ t=10 | H∞ t=100 | H∞ t=1000 | error t=10 | error t=100 | error t=1000 |
|---|---|---|---|---|---|---|---|---|
| 4 | 1000 | ok | 2.93e-09 | 2.83e-09 | 3.24e-09 | 8.54e-14 | 1.18e-11 | 1.12e-10 |
### gauge-wave-0.01

| ρ | last finite output, t | status | H∞ t=10 | H∞ t=100 | H∞ t=1000 | error t=10 | error t=100 | error t=1000 |
|---|---|---|---|---|---|---|---|---|
| 4 | 500 | crashed | 6.18e-08 | 1.21e-05 | — | 1.38e-08 | 1.58e-06 | — |
### gauge-wave-0.1

| ρ | last finite output, t | status | H∞ t=10 | H∞ t=100 | H∞ t=1000 | error t=10 | error t=100 | error t=1000 |
|---|---|---|---|---|---|---|---|---|
| 4 | 20 | crashed | 6.73e-05 | — | — | 1.70e-06 | — | — |
## spec_damped

### robust-stability

| ρ | last finite output, t | status | H∞ t=10 | H∞ t=100 | H∞ t=1000 | error t=10 | error t=100 | error t=1000 |
|---|---|---|---|---|---|---|---|---|
| 4 | 1000 | ok | 1.93e-07 | 8.68e-08 | 1.63e-08 | 2.38e-11 | 2.05e-11 | 1.12e-10 |
Growth: ρ = 4: H∞ ×0.08 from t = 10 to 1000

### linear-wave

| ρ | last finite output, t | status | H∞ t=10 | H∞ t=100 | H∞ t=1000 | error t=10 | error t=100 | error t=1000 |
|---|---|---|---|---|---|---|---|---|
| 4 | 1000 | ok | 6.60e-10 | 7.24e-10 | 9.26e-10 | 1.63e-13 | 4.16e-12 | 1.04e-10 |
### gauge-wave-0.01

| ρ | last finite output, t | status | H∞ t=10 | H∞ t=100 | H∞ t=1000 | error t=10 | error t=100 | error t=1000 |
|---|---|---|---|---|---|---|---|---|
| 4 | 1000 | diverged (H∞ > 1e-3) | 1.04e-07 | 6.21e-06 | 1.31e+01 | 1.21e-08 | 7.60e-07 | 2.35e+02 |
### gauge-wave-0.1

| ρ | last finite output, t | status | H∞ t=10 | H∞ t=100 | H∞ t=1000 | error t=10 | error t=100 | error t=1000 |
|---|---|---|---|---|---|---|---|---|
| 4 | 40 | crashed | 6.45e-05 | — | — | 1.59e-06 | — | — |
