"""Tune the actor and critic learning rates for the two-filter CartPole trainer."""

from pathlib import Path

from run_ddpg_tuning import main


OUTPUT_DIR = (Path(__file__).resolve().parents[2] / 'Hyperparameter Tuning'
              / 'KANs' / 'DDPG' / '2-filter 3-hidden-layers')


if __name__ == '__main__':
    main('KAN_CartPole_continuous_HPC', '2filt 3L', output_dir=OUTPUT_DIR)
