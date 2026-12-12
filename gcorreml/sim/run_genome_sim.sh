#!/bin/bash
# Genome-wide simulation driver: R flat-calibration replicates over all 591 hm3 blocks,
# plus one stratified replicate (rep 1) for tau recovery and the genome-wide timing.
# usage: run_genome_sim.sh EIGEN_DIR SNP_TABLE OUT_DIR NREP [THREADS]
set -euo pipefail
EIGEN=$1; SNPS=$2; OUT=$3; NREP=$4; THREADS=${5:-4}
BIN=$(dirname "$0")/..
mkdir -p "$OUT"
MA=$(seq -s, 1 10 | sed "s|\([0-9]*\)|$OUT/rep_t\1.ma|g")
for rep in $(seq 1 "$NREP"); do
  echo "== rep $rep =="
  "$BIN/simz" --eigen "$EIGEN" --snps "$SNPS" --out "$OUT/rep" --seed "$rep" --threads "$THREADS"
  "$BIN/gcorreml" --eigen "$EIGEN" --snps "$SNPS" --sumstats "$MA" \
    --out "$OUT/flat_rep$rep" --threads "$THREADS" 2> "$OUT/flat_rep$rep.log"
  tail -2 "$OUT/flat_rep$rep.log"
  if [ "$rep" -eq 1 ]; then
    "$BIN/gcorreml" --eigen "$EIGEN" --snps "$SNPS" --sumstats "$MA" \
      --annot-cols coding,score,nullbin --out "$OUT/strat_rep1" --threads "$THREADS" \
      2> "$OUT/strat_rep1.log"
    tail -3 "$OUT/strat_rep1.log"
  fi
  rm -f "$OUT"/rep_t*.ma
done
mv "$OUT/rep_truth_gcov.tsv" "$OUT/truth_gcov.tsv"
mv "$OUT/rep_truth_ecov.tsv" "$OUT/truth_ecov.tsv"
mv "$OUT/rep_truth_tau.tsv" "$OUT/truth_tau.tsv"
echo "done: $OUT"
