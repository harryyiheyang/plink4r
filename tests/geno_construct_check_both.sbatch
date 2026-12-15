#!/bin/bash
# PI 12-14 ("OK，这个你来让fable 5.2出设计，opus 5.5写，sonnet 5.5测试，你验收")
# Stage 1 (base) then stage 2 (full) in one job, so the queue is waited for once:
#   sbatch -n 1 -c 2 --mem=12G -t 03:00:00 --constraint=icosa256gb --exclude=compt[263-271,273-289,291],compt371,compt372 \
#          -o <log> geno_construct_check_both.sbatch
D=$HOME/SuSiE4I_Simulation/code/geno_construct_20261214/tester
bash $D/geno_construct_check.sbatch base
RC1=$?
echo "=========== stage 1 finished, exit $RC1 ==========="
bash $D/geno_construct_check.sbatch full
RC2=$?
echo "=========== stage 2 finished, exit $RC2 ==========="
[ $RC1 = 0 ] && [ $RC2 = 0 ]
