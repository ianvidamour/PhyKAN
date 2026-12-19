"""Seeds of one run. Every random stream of a network follows from its run number:

    stream                                   seed
    training episode starts                  run
    actor start weights                      ACTOR + run
    critic start weights                     CRITIC + run
    action noise during training             NOISE + run
    minibatch order                          MINIBATCH + run
    warm-up states (first normalisation)     WARMUP + run

Run numbers stay below 100,000, so the streams never overlap. The test starts use one fixed seed
(common/selection.py, TEST_SEED = 1,000,000), the same for every network.
"""
ACTOR = 100_000
CRITIC = 200_000
NOISE = 300_000
MINIBATCH = 400_000
WARMUP = 500_000
