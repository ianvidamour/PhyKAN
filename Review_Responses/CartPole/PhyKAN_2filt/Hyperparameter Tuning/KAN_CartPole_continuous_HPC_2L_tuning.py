"""Tune the actor and critic learning rates for the two-hidden-layer CartPole trainer."""

from run_ddpg_tuning import main


if __name__ == '__main__':
    main('KAN_CartPole_continuous_HPC_2L', '6filt 2L')
