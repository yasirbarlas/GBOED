#!/bin/bash
#SBATCH --job-name ces_bayes
#SBATCH --partition=fill
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=50GB
#SBATCH --time=96:00:00
#SBATCH -e results/%x_%j.e
#SBATCH -o results/%x_%j.o
#SBATCH --error err_bayes.err
#SBATCH --output out_bayes.output

module load apps/binapps/anaconda3/2022.10
source activate gen_bayes

python --version

lscpu

#pip freeze
#Run your script.

n=50
seeds=($(seq 50 50 $((n*50))))
for id in "${seeds[@]}"
do
   python3 ../ces.py --seed=$id --T=10 --N=10000 --M=100 --name="" --typs="gibbs-nmc" --inference="gibbs" --lengthscale=20.0 --variance=8.0 --num-acquisition=500 --observation-sd=0.05 --w=0.6 --chosen-loss="neg-log" --misspecification="none" --actual-observation-sd=0.05 --c-imq=0.0 --b-use-expdecay=False --b-expdecay-imq=0.0 --proposal="model" --importance-weight=True --gibbs-kl-model-predictive=False
done
