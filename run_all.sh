#!/bin/bash
# Run all experiments end-to-end. Skips runs whose result files already exist.
# Total time on a laptop CPU: roughly 40-70 minutes (mostly LunarLander).

set -e
cd "$(dirname "$0")"
mkdir -p results figures

echo "=========================================="
echo "Mechanism reproductions (tabular, fast)"
echo "=========================================="
[ -f results/paper_figure1.json ] || python paper_figure1.py
[ -f results/paper_theorem2.json ] || python paper_theorem2.py
[ -f results/paper_figure2.json ] || python paper_figure2.py

echo ""
echo "=========================================="
echo "Supplementary tabular experiments"
echo "=========================================="
[ -f results/toy_mdp.json ]      || python toy_mdp.py
[ -f results/toy_mdp_scan.json ] || python toy_mdp_scan.py
echo ""
echo "=========================================="
echo "Deep RL: lightweight substitute for Atari"
echo "=========================================="

run_one() {
    local env=$1
    local algo=$2     # "dqn" or "ddqn"
    local seed=$3
    local noisy=$4    # "true" or "false"
    local steps=$5
    local eval_every=$6
    local eps_decay=$7

    local suffix=""
    [ "$noisy" = "true" ] && suffix="_noisy"
    local outfile="results/${env}${suffix}_${algo}_seed${seed}.json"

    if [ -f "$outfile" ]; then
        echo "[skip] $outfile already exists"
        return
    fi

    local double_flag="False"
    [ "$algo" = "ddqn" ] && double_flag="True"

    echo "[run]  $env algo=$algo seed=$seed noisy=$noisy steps=$steps"
    python -u -c "
from train import train, save_history
import time
t0 = time.time()
h = train(
    env_id='$env',
    double=$double_flag,
    seed=$seed,
    total_steps=$steps,
    eval_every=$eval_every,
    log_every=$((steps / 5)),
    eps_decay_steps=$eps_decay,
    noisy_reward=$([ "$noisy" = "true" ] && echo "True" || echo "False"),
    noise_sigma=1.0,
    verbose=True,
)
save_history(h, 'results')
print(f'  elapsed: {time.time()-t0:.1f}s, last bias: {h[\"overestimation\"][-1]:+.2f}')
"
}

echo "=========================================="
echo "CartPole-v1 (standard reward)"
echo "=========================================="
for seed in 0 1 2; do
    run_one CartPole-v1 dqn  $seed false 50000 2500 15000
    run_one CartPole-v1 ddqn $seed false 50000 2500 15000
done

echo ""
echo "=========================================="
echo "CartPole-v1 (noisy reward, sigma=1.0)"
echo "=========================================="
for seed in 0 1 2; do
    run_one CartPole-v1 dqn  $seed true 50000 2500 15000
    run_one CartPole-v1 ddqn $seed true 50000 2500 15000
done

echo ""
echo "=========================================="
echo "LunarLander-v3"
echo "=========================================="
for seed in 0 1 2; do
    run_one LunarLander-v3 dqn  $seed false 80000 4000 40000
    run_one LunarLander-v3 ddqn $seed false 80000 4000 40000
done

echo ""
echo "=========================================="
echo "All experiments complete. Generating figures..."
echo "=========================================="
python make_plots.py
