"""Width and learning-rate grid shared by the SiLU and ReLU MLP controls."""

from run_ddpg_tuning import OUTPUT_DIR, main as run_sweep


NETWORK_SIZES = (('Small', 20), ('Medium', 100), ('Large', 250))
LEARNING_RATES = (1e-3, 5e-3, 1e-4, 5e-4, 1e-5)


def main(trainer_module, activation):
    output_dir = (OUTPUT_DIR.parents[2] / 'Hyperparameter Tuning' / 'MLPs'
                  / 'DDPG' / activation / '3-hidden-layers')
    run_sweep(
        trainer_module,
        f'MLP {activation}',
        network_sizes=NETWORK_SIZES,
        learning_rates=LEARNING_RATES,
        trainer_dir=OUTPUT_DIR.parent / f'{activation}_DDPG',
        output_dir=output_dir,
    )
