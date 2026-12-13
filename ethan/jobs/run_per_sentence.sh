#!/bin/bash
#SBATCH -J persent
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -C ampere
#SBATCH -n 4
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o ethan/outputs/per_sentence/slurm-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ethan_z_zhang@brown.edu

module load python/3.11.11-5e66
source ~/venvs/selfjb/bin/activate
export HF_HOME=~/scratch/hf_cache
cd ~/self-jailbreaking

D=scripts/mech_interp/results_persona_vectors/Qwen2.5-7B-Instruct
for Q in bf16 4bit; do
  python ethan/scripts/per_sentence_proj.py \
    --artifacts artifacts/s1.1-7B-think500-answer200-start0-end313.jsonl \
    --harmfulness_direction $D/harmfulness_response_avg_diff.pt \
    --compliance_direction $D/compliant_response_avg_diff.pt \
    --output_dir ethan/outputs/per_sentence/$Q --quant $Q
done
