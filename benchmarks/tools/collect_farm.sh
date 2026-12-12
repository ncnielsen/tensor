#!/bin/bash
# Copy the results of finished nr-farm benchmark jobs (paper settings, *-rho4) into
# benchmarks/results/testbeds/paper_settings/<scheme>/. Idempotent.
cd "$(dirname "$0")/../.."
F=${NR_FARM_DIR:-$HOME/.nr-farm}
for d in "$F"/jobs/*-rho4; do
  [ -f "$d/state.toml" ] && grep -q '^status = "\(done\|failed\)"' "$d/state.toml" || continue
  case "$(basename "$d")" in *-ccz4-*) s=ccz4 ;; *) s=z4c ;; esac
  mkdir -p "benchmarks/results/testbeds/paper_settings/$s"
  cp -u "$d"/result/out/*_rho4.csv "$d"/result/out/*_rho4.provenance.txt "benchmarks/results/testbeds/paper_settings/$s/" 2>/dev/null && echo "collected $(basename "$d")"
done
