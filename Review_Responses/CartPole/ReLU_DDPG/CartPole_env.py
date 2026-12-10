#!/usr/bin/env python3

import numpy as np


class CartpoleEnvironment:
    def reset(self):
        x = 0.1 * (np.random.ranf(1) - 0.5)
        xdot = 0.1 * (np.random.ranf(1) - 0.5)
        theta = 0.1 * (np.random.ranf(1) - 0.5)
        thetadot = 0.1 * (np.random.ranf(1) - 0.5)
        return x[0], xdot[0], theta[0], thetadot[0], True

    def return_thetadotdot(self, theta, thetadot, xdot, F):
        mc = 1
        m = 0.1
        length = 0.5
        g = 9.8
        return (
            g * np.sin(theta)
            - np.cos(theta)
            * (
                (F + m * length * np.sin(theta) * thetadot ** 2)
                / (mc + m)
            )
        ) / (
            length
            * (
                4 / 3
                - (m * np.cos(theta) ** 2) / (mc + m)
            )
        )

    def return_xdotdot(self, theta, thetadot, thetadotdot, xdot, F):
        mc = 1
        m = 0.1
        length = 0.5
        return (
            F
            + m
            * length
            * (
                np.sin(theta) * thetadot ** 2
                - thetadotdot * np.cos(theta)
            )
        ) / (mc + m)

    def integrate(self, F, x, xdot, theta, thetadot):
        F = 5 * F
        thetadotdot = self.return_thetadotdot(
            theta,
            thetadot,
            xdot,
            F,
        )
        xdotdot = self.return_xdotdot(
            theta,
            thetadot,
            thetadotdot,
            xdot,
            F,
        )
        thetadotnew = thetadot + 0.02 * thetadotdot
        xdotnew = xdot + 0.02 * xdotdot
        thetanew = theta + thetadotnew * 0.02
        xnew = x + xdotnew * 0.02
        return xnew, xdotnew, thetanew, thetadotnew

    def failure_check(self, x, xdot, theta, thetadot):
        if np.abs(x) > 2.4:
            return False
        if np.abs(theta) > 0.2095:
            return False
        return True

    def step_environment(self, F, x, xdot, theta, thetadot, upright):
        xnew, xdotnew, thetanew, thetadotnew = self.integrate(
            F,
            x,
            xdot,
            theta,
            thetadot,
        )
        for _ in range(1, 5):
            xnew, xdotnew, thetanew, thetadotnew = self.integrate(
                F,
                xnew,
                xdotnew,
                thetanew,
                thetadotnew,
            )
        upright = self.failure_check(x, xdot, theta, thetadot)
        if upright:
            reward = self.reward_shaping(
                [xnew, xdotnew, thetanew, thetadotnew],
                1,
            )
        else:
            reward = np.array([-1.0])
        return xnew, xdotnew, thetanew, thetadotnew, upright, reward

    def reward_shaping(self, state, reward):
        x, x_dot, theta, theta_dot = state
        shaped_reward = np.copy(reward)
        shaped_reward = shaped_reward - np.abs(x)
        shaped_reward = shaped_reward - 0.1 * np.abs(x_dot)
        shaped_reward = shaped_reward - np.abs(theta)
        shaped_reward = shaped_reward - 0.5 * np.abs(theta_dot)
        return shaped_reward
