"""Tune the actor and critic learning rates for the two-filter CartPole trainer."""

from run_ddpg_tuning import main


if __name__ == '__main__':
    main('KAN_CartPole_continuous_HPC', '2filt 3L')
