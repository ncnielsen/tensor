# Where does the ADM-mass rise come from? (7 December 2026, GPU runs on iconia)

ΔM/M₀ (ADM mass on R = 9.5) at t = 2, 3, 4, 6, 8, central strength A = 0.042426:

| run | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| h = 0.1, half 11, NewRad (Gate C run) | +0.95 | +2.27 | +3.85 | +1.71 | −0.58 |
| same, β frozen (`_frozenshift`) | +0.95 | +2.29 | +3.89 | +1.91 | −0.35 |
| same, α and β frozen (`_frozen`) | +0.95 | +2.29 | +3.90 | +2.08 | −0.09 |
| same, plain Sommerfeld (`_plainbc`) | −4.12 | −7.69 | −10.81 | −16.42 | −16.60 |
| h = 0.149, half 11 | +1.33 | +1.15 | +1.88 | +0.03 | −1.95 |
| h = 0.149, half 15 (`_half15`) | +0.01 | +0.01 | +0.04 | +1.52 | +2.50 |

- Not a gauge effect: freezing the lapse and shift changes nothing before t = 4.
- It is the outer boundary: with the box at ±15 the mass is constant (0.04%) until
  t ≈ 5.5 = 15 − 9.5, when a signal from the boundary can first reach the sphere. At ±11
  the sphere is 1.5 from the faces. The plain condition loses mass (−11%); NewRad (p = 4)
  overcorrects, by more at finer h.
- Ψ₄ (FFI to t = 8, h = 0.149): half 15 vs half 11 changes the cap E by −0.6% (R = 8) and
  +0.8% (R = 9), cap J_z by +0.8% / +1.0%.
