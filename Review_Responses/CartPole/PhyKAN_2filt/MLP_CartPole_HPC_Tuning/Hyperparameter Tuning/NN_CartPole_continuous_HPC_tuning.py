"""Tune actor and critic learning rates for the SiLU CartPole MLP."""

from run_mlp_ddpg_tuning import main


if __name__ == '__main__':
    main('NN_CartPole_continuous_HPC', 'SiLU')
