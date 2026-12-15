#!/bin/bash
# PI 12-14 ("OK，这个你来让fable 5.2出设计，opus 5.5写，sonnet 5.5测试，你验收")
# The one job of a stage. Submit (from the login node, scripts under ~/SuSiE4I_Simulation/code/geno_construct_20261214/tester/):
#   sbatch -n 1 -c 2 --mem=12G -t 01:30:00 --constraint=icosa256gb --exclude=compt[263-271,273-289,291],compt371,compt372 \
#          -o <log> geno_construct_check.sbatch <base|full>
# base: base-commit tarball only; checks A vs A' (two geno_open of one PGEN) -- exercises the harness.
# full: also the writer's tarball; B = geno_construct(); geno_write bytes of base vs writer build compared with cmp.
# Tarballs (git archive --format=tar.gz --prefix=plink4r/) are expected in $W: p4r_base.tgz, p4r_writer.tgz.
STAGE=${1:-base}
W=/mnt/vstor/SOM_EPBI_XXZ10/yxy1234/Large_Temp/geno_construct_20261214/tester
D=$HOME/SuSiE4I_Simulation/code/geno_construct_20261214/tester
THREADS=2
module load R/4.4.0 GSL >/dev/null 2>&1
export MAKEFLAGS="-j4"
cd $W || exit 2
echo "job ${SLURM_JOB_ID} on $(hostname), stage $STAGE, $(date)"
rm -rf $W/lib_base_$STAGE $W/lib_writer_$STAGE $W/write_a_$STAGE $W/write_b_$STAGE
mkdir -p $W/lib_base_$STAGE $W/lib_writer_$STAGE
R CMD INSTALL --no-docs -l $W/lib_base_$STAGE $W/p4r_base.tgz > $W/install_base_$STAGE.log 2>&1 || { tail -30 $W/install_base_$STAGE.log; echo "base install FAILED"; exit 3; }
LIBMAIN=$W/lib_base_$STAGE; LIBB=$W/lib_base_$STAGE
if [ "$STAGE" = full ]; then
  R CMD INSTALL --no-docs -l $W/lib_writer_$STAGE $W/p4r_writer.tgz > $W/install_writer_$STAGE.log 2>&1 || { tail -40 $W/install_writer_$STAGE.log; echo "writer install FAILED"; exit 3; }
  LIBMAIN=$W/lib_writer_$STAGE; LIBB=$W/lib_writer_$STAGE
fi
echo "installed: $(date)"
Rscript $D/geno_construct_check.R main $W $THREADS $STAGE $LIBMAIN > $W/main_$STAGE.log 2>&1
RC_MAIN=$?
tail -n 200 $W/main_$STAGE.log
# geno_write byte check (design 4.5): base build vs (writer build | base build again)
Rscript $D/geno_construct_check.R write $W/lib_base_$STAGE $W/write_a_$STAGE > $W/write_a_$STAGE.log 2>&1
Rscript $D/geno_construct_check.R write $LIBB $W/write_b_$STAGE > $W/write_b_$STAGE.log 2>&1
RES=$W/result_$STAGE.tsv
# geno_open cross-check: each library in its own process dumps fields and products of the reference PGENs; identical()
Rscript $D/geno_construct_check.R dump $W/lib_base_$STAGE $W/run_$STAGE $W/dump_base_$STAGE.rds > $W/dump_a_$STAGE.log 2>&1
Rscript $D/geno_construct_check.R dump $LIBB $W/run_$STAGE $W/dump_b_$STAGE.rds > $W/dump_b_$STAGE.log 2>&1
Rscript $D/geno_construct_check.R cmpdump $W/dump_base_$STAGE.rds $W/dump_b_$STAGE.rds $RES > $W/cmpdump_$STAGE.log 2>&1 || echo "cmpdump FAILED: see $W/cmpdump_$STAGE.log"
for f in hc_null hc_0.1; do
  for e in pgen pvar psam; do
    if cmp -s $W/write_a_$STAGE/$f.$e $W/write_b_$STAGE/$f.$e && [ -s $W/write_a_$STAGE/$f.$e ]; then
      printf "geno_write.cmp.%s.%s\tpass\t\tbytes %s\n" $f $e $(stat -c %s $W/write_a_$STAGE/$f.$e) >> $RES
    else
      printf "geno_write.cmp.%s.%s\tFAIL\t%s\t\n" $f $e "$(cmp $W/write_a_$STAGE/$f.$e $W/write_b_$STAGE/$f.$e 2>&1 | head -1)" >> $RES
    fi
  done
done
echo; echo "==== FINAL TABLE (stage $STAGE) ===="
column -t -s $'\t' $RES
NFAIL=$(awk -F'\t' 'NR>1 && $2=="FAIL"' $RES | wc -l)
echo "FAIL rows: $NFAIL; R exit status: $RC_MAIN"
[ "$NFAIL" = 0 ] && [ "$RC_MAIN" = 0 ]
