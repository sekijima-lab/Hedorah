#!/bin/bash
#$ -cwd
#$ -t 1-5:1
#$ -l node_q=1
#$ -l h_rt=24:00:00
#
# Re-run of the experiments reported in the paper.
#
#   qsub lig.rerun.job.sh <3zos|6lu7> <normal|sigmoid|nonormal> [time_limit_sec]
#
# One submission runs five independent searches (task IDs 1-5) for about
# 23.5 hours each. Submit the same command on three consecutive days: the
# first submission starts a fresh search, and each later one continues it by
# reloading the search tree and the Pareto front saved in the run directory.
#
# The six settings of the paper:
#   3zos normal    (A)      6lu7 normal    (D)   SBMolGen's docking reward
#   3zos sigmoid   (B)      6lu7 sigmoid   (E)   sigmoid-activated, threshold -5
#   3zos nonormal  (C)      6lu7 nonormal  (F)   linear, r = -score
#
# Results are written to $REL_ROOT/<target>_<reward>/data<task id>/, where
# REL_ROOT is a path relative to this repository. It defaults to a directory
# outside the repository so that run output is never committed here.
#
#   qsub -v LOAD_TREE=False lig.rerun.job.sh 3zos sigmoid   # day 1
#   qsub -v LOAD_TREE=True  lig.rerun.job.sh 3zos sigmoid   # days 2 and 3
#
# Leaving LOAD_TREE unset decides it from whether a saved tree is present.

REL_ROOT=${REL_ROOT:-/../mermaid/rerun}

# Exploration constant of the tree policy. The paper writes the exploration
# term as sqrt(c ln n_parent / n_s); the code computes UCB_C*sqrt(2 ln ...),
# so UCB_C=1/sqrt(2) corresponds to c=1 and UCB_C=1 to c=2.
UCB_C=${UCB_C:-0.7071067811865476}
UCB_TAG=${UCB_TAG:-c$(printf '%s' "$UCB_C" | tr -d '.' | cut -c1-4)}

TARGET=$1
FUNC=$2
TLIMIT=${3:-$((23*60*60 + 30*60))}
TASK=${SGE_TASK_ID:-1}

usage() {
    echo "usage: $0 <3zos|6lu7> <normal|sigmoid|nonormal> [time_limit_sec]" >&2
    exit 1
}

case "$TARGET" in
    3zos) PROTEIN="3zosA_prepared"; CENTER="[-7.5,2.5,-40]"         ; BOX="[24,20,20]" ;;
    6lu7) PROTEIN="6lu7_prepared" ; CENTER="[-5.086,14.329,69.900]" ; BOX="[16,20,20]" ;;
    *) usage ;;
esac

case "$FUNC" in
    normal)   DOCK="Docking" ;;
    sigmoid)  DOCK="SigmoidDocking" ;;
    nonormal) DOCK="NonNormalizeDocking" ;;
    *) usage ;;
esac

REL="${REL_ROOT}/${TARGET}_${FUNC}_${UCB_TAG}/data${TASK}"
DATA_DIR="$(pwd)${REL}"

# First submission: lay out the run directory from the template.
if [ ! -d "$DATA_DIR" ]; then
    mkdir -p "$(dirname "$DATA_DIR")" || exit 1
    cp -r data_templete "$DATA_DIR" || exit 1
    cp Data/input/init_smiles.smi "$DATA_DIR/input/init_smiles.smi" || exit 1
    echo "Created $DATA_DIR"
fi

# Day 1 starts a fresh search, later submissions continue it. Set LOAD_TREE
# explicitly (False on the first day, True afterwards) or leave it unset to
# decide from whether a saved tree is present.
if [ -z "${LOAD_TREE:-}" ]; then
    if [ -n "$(ls -A "$DATA_DIR/output/tree_save" 2>/dev/null)" ]; then
        LOAD_TREE=True
    else
        LOAD_TREE=False
    fi
fi

echo "target=$TARGET reward=$DOCK task=$TASK isLoadTree=$LOAD_TREE limit=${TLIMIT}s"
date

source ~/.bashrc
module load miniconda cuda/12.1
# Take conda from the module rather than a hard-coded path. The installed
# version changes: the earlier scripts still pointed at 24.1.2, which is gone.
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-mermaid-cuda121}" || exit 1
# Two environments of this name exist, under big_shared and under
# shared_space. Record which one was used.
echo "conda env: $CONDA_PREFIX"
python -c "import torch, rdkit; print('torch', torch.__version__, '/ rdkit', rdkit.__version__)" || exit 1

python Generator/mcts.py \
    mcts.data_dir="${REL}/" \
    mcts.out_dir="${REL}/output/" \
    mcts.in_smiles_file="${REL}/input/init_smiles.smi" \
    mcts.isLoadTree=${LOAD_TREE} \
    mcts.time_limit_sec=${TLIMIT} \
    mcts.n_iter=1 \
    mcts.seed=$((42 + TASK)) \
    mcts.ucb_c=${UCB_C} \
    reward.reward_list="['${DOCK}', 'QED', 'Toxicity']" \
    reward.protein_name="${PROTEIN}" \
    reward.center="${CENTER}" \
    reward.box="${BOX}" \
    reward.spacing=1.000

STATUS=$?
conda deactivate
date
exit $STATUS
