#!/bin/bash
# End-to-end checks of epr on synthetic data (tests/sim_epr.py).
# usage: run_checks.sh WORK_DIR NREP [THREADS] [GAMMAS="0.95 0.85 1"]   (run from epr/, after make build/<isa>/epr and
#        gcorreml's build/<isa>/gcorreml_xkernel, gcorreml_single_mcp; ISA from the environment, default avx2)
# Per replicate and true gamma (1: no LD mismatch): kernels (--band 0); gcorreml_single_mcp against epr --gamma 1
# (components identical); epr with the profile over gamma. Writes WORK_DIR/results.tsv.
set -euo pipefail
W=$1; NREP=$2; T=${3:-4}; GAMMAS=${4:-"0.95 0.85 1"}; ISA=${ISA:-avx2}
HERE=$(cd "$(dirname "$0")/.." && pwd)
E=$HERE/build/$ISA/epr; G=$HERE/../gcorreml/build/$ISA
mkdir -p "$W"
echo -e "truth_gamma\trep\tsame_as_gcorreml_at_gamma1\tgamma\th2\th2_se\ta\ta_se\th2_sparse\th2_broad\tsel_null\th2_gamma1\ta_gamma1\tsel_null_gamma1\tlr_gamma" > "$W/results.tsv"
i=0
for g in $GAMMAS; do
  i=$((i + 1))
  for rep in $(seq 1 "$NREP"); do
    D=$W/g${g}_r$rep
    python3 "$HERE/tests/sim_epr.py" "$D" "$((rep + 1000 * i))" "$g"
    mkdir -p "$D/xk"
    C="--eigen $D/panel --snps $D/snp_table.tsv --sumstats $D/trait.tsv --kernels $D/xk --annot-cols sparse,broad,null --threads $T"
    "$G/gcorreml_xkernel" --eigen "$D/panel" --snps "$D/snp_table.tsv" --annot-cols sparse,broad,null --out "$D/xk" --band 0 --threads "$T" 2> "$D/xk.log"
    "$G/gcorreml_single_mcp" $C --out "$D/gc" 2> "$D/gc.log"
    "$E" $C --gamma 1 --out "$D/epr1" 2> "$D/epr1.log"
    "$E" $C --out "$D/epr" 2> "$D/epr.log"
    same=$(cmp -s <(cut -f1-8 "$D/gc_components.tsv") <(cut -f1-8 "$D/epr1_components.tsv") && echo yes || echo NO)
    awk -v g="$g" -v rep="$rep" -v same="$same" 'BEGIN{FS=OFS="\t"}
      FILENAME==ARGV[1] && FNR==2 {gh=$5; h2=$1; h2se=$2; a=$3; ase=$4; lr=2*($8-$9)}
      FILENAME==ARGV[2] && $1=="sparse" {hs=$4} FILENAME==ARGV[2] && $1=="broad" {hb=$4} FILENAME==ARGV[2] && $1=="null" {sn=$6}
      FILENAME==ARGV[3] && FNR==2 {h0=$1; a0=$3}
      FILENAME==ARGV[4] && $1=="null" {sn0=$6}
      END{print g, rep, same, gh, h2, h2se, a, ase, hs, hb, sn, h0, a0, sn0, lr}' \
      "$D/epr_summary.tsv" "$D/epr_components.tsv" "$D/epr1_summary.tsv" "$D/epr1_components.tsv" >> "$W/results.tsv"
    rm -rf "$D/panel" "$D/xk" "$D/snp_table.tsv" "$D/trait.tsv"
  done
done
