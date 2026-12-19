"""Constants of the fixed normalisation rule.

A hidden PhyKAN node is the sigmoid h = 1 / (1 + exp(-u / S)).
RHO: fraction of the sigmoid's maximum slope that must be kept.
DELTA: largest fraction of a batch allowed outside the sensitive interval [-T, T].
GAMMA = T sqrt(DELTA) is the rule's scale (0.19708...). It is proportional to S: for a unit
whose sigmoid has width 1 (SiLU), the same rule gives 2 * GAMMA.
"""
import math

S = 0.5
RHO = 0.5
DELTA = 0.05
EPS = 1e-5          # added to the batch variance, as in standard batch normalisation

_q = math.sqrt(1 - RHO)
T = S * math.log((1 + _q) / (1 - _q))     # half-width of the sensitive interval
GAMMA = T * math.sqrt(DELTA)              # the rule's scale for the PhyKAN node
