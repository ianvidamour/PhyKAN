"""Tune the actor and critic learning rates for the two-hidden-layer CartPole trainer."""

from pathlib import Path

from run_ddpg_tuning import main


OUTPUT_DIR = (Path(__file__).resolve().parents[2] / 'Hyperparameter Tuning'
              / 'KANs' / 'DDPG' / '6-filter 2-hidden-layers')


if __name__ == '__main__':
    main('KAN_CartPole_continuous_HPC_2L', '6filt 2L', output_dir=OUTPUT_DIR)
