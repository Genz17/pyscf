#!/bin/bash

#SBATCH -e install.err
#SBATCH -o install.log
#SBATCH -A xiaodiwu-prj-cmsc
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 64:00:00
#SBATCH --mem-per-cpu=4gb
#SBATCH --mail-type=BEGIN,END
#SBATCH --mail-user=genz@umd.edu

source .venv/bin/activate

pip install -v -e .
pip install numpy
pip install scipy
pip install matplotlib
