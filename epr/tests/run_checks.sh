#!/bin/bash
# End-to-end checks of epr on synthetic data (tests/sim_epr.py).
# usage: run_checks.sh WORK_DIR NREP [THREADS]   (run from epr/, after make build/<isa>/epr and gcorreml's
#        build/<isa>/gcorreml_xkernel, gcorreml_single_mcp; ISA from the environment, default avx2)
# Per replicate and truth (n_eff 450: LD mismatch; 0: none): kernels (--band 0); gcorreml_single_mcp against
# epr --nu 0 (components identical); epr with the profile. Writes WORK_DIR/results.tsv.
set -euo pipefail
W=$1; NREP=$2; T=${3:-4}; ISA=${ISA:-avx2}
HERE=$(cd "$(dirname "$0")/.." && pwd)
E=$HERE/build/$ISA/epr; G=$HERE/../gcorreml/build/$ISA
mkdir -p "$W"
echo -e "truth_neff\trep\tsame_as_gcorreml_at_nu0\tn_eff\th2\th2_se\ta\ta_se\th2_sparse\th2_broad\tsel_null\th2_nu0\ta_nu0\tsel_null_nu0\tlr_nu" > "$W/results.tsv"
for neff in 450 0; do
  for rep in $(seq 1 "$NREP"); do
    D=$W/n${neff}_r$rep
    python3 "$HERE/tests/sim_epr.py" "$D" "$((rep + 1000 * (neff > 0)))" "$neff"
    mkdir -p "$D/xk"
    C="--eigen $D/panel --snps $D/snp_table.tsv --sumstats $D/trait.tsv --kernels $D/xk --annot-cols sparse,broad,null --threads $T"
    "$G/gcorreml_xkernel" --eigen "$D/panel" --snps "$D/snp_table.tsv" --annot-cols sparse,broad,null --out "$D/xk" --band 0 --threads "$T" 2> "$D/xk.log"
    "$G/gcorreml_single_mcp" $C --out "$D/gc" 2> "$D/gc.log"
    "$E" $C --nu 0 --out "$D/epr0" 2> "$D/epr0.log"
    "$E" $C --neff-lo 50 --neff-hi 1e5 --out "$D/epr" 2> "$D/epr.log"
    same=$(cmp -s <(cut -f1-8 "$D/gc_components.tsv") <(cut -f1-8 "$D/epr0_components.tsv") && echo yes || echo NO)
    awk -v neff="$neff" -v rep="$rep" -v same="$same" 'BEGIN{FS=OFS="\t"}
      FILENAME==ARGV[1] && FNR==2 {ne=$6; h2=$1; h2se=$2; a=$3; ase=$4; lr=2*($11-$12)}
      FILENAME==ARGV[2] && $1=="sparse" {hs=$4} FILENAME==ARGV[2] && $1=="broad" {hb=$4} FILENAME==ARGV[2] && $1=="null" {sn=$6}
      FILENAME==ARGV[3] && FNR==2 {h0=$1; a0=$3}
      FILENAME==ARGV[4] && $1=="null" {sn0=$6}
      END{print neff, rep, same, ne, h2, h2se, a, ase, hs, hb, sn, h0, a0, sn0, lr}' \
      "$D/epr_summary.tsv" "$D/epr_components.tsv" "$D/epr0_summary.tsv" "$D/epr0_components.tsv" >> "$W/results.tsv"
    rm -rf "$D/panel" "$D/xk" "$D/snp_table.tsv" "$D/trait.tsv"
  done
done
