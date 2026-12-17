#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 16 11:58:51 2025

@author: ian
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from PhyKAN_Util_actorcritic import *
from pv_support import (
    KAN_NETWORK_WIDTHS,
    evaluate_actor_power,
    find_power_curve,
    reward_kan_evaluation,
    state_normalisation,
    step_agent as shared_step_agent,
    step_power,
)

return_reward = reward_kan_evaluation

def step_agent(state, actor_model, power_data, current_data, ratio):
    return shared_step_agent(
        state,
        actor_model,
        power_data,
        current_data,
        ratio,
        reward_kan_evaluation,
        clip_voltage=False,
        scalar_action=False,
    )


def evaluate_saved_runs(script_dir, show=True):
    torch.set_default_device('cpu')
    power_data = np.load(script_dir / 'power_data.npy')
    current_data = np.load(script_dir / 'current_data.npy')
    performance = np.zeros((len(KAN_NETWORK_WIDTHS), 10))

    for width_index, network_width in enumerate(KAN_NETWORK_WIDTHS):
        for run in range(10):
            np.random.seed(run)
            actor_path = (
                script_dir
                / 'HPC_Data'
                / 'Control'
                / 'Matched_Penalty'
                / 'KANs'
                / '1L_6filt'
                / f'Actor network, PV Control, Matched_Penalty, N={network_width}, run {run}.pt'
            )
            actor_network = torch.load(
                actor_path,
                weights_only=False,
            )
            performance[width_index, run] = evaluate_actor_power(
                actor_network,
                power_data,
                current_data,
                reward_kan_evaluation,
                clip_voltage=False,
                scalar_action=False,
            )
            print(performance[width_index, run])

    np.save(script_dir / 'PV_KAN_Matched_Penalty_scores.npy', performance)
    if show:
        plt.figure()
        plt.title('Simulation')
        plt.plot(KAN_NETWORK_WIDTHS, performance.mean(axis=1))
        plt.fill_between(
            KAN_NETWORK_WIDTHS,
            performance.mean(axis=1) - performance.std(axis=1),
            performance.mean(axis=1) + performance.std(axis=1),
            alpha=0.2,
        )
        plt.show()
    return performance


if __name__ == '__main__':
    evaluate_saved_runs(Path(__file__).resolve().parent)
