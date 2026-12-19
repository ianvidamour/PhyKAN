# PV PhyKAN: one hidden layer, two filters per edge

Width 20 (600 actor parameters) for all 9×3 tuning runs. Actor rates 0.0003, 0.001, 0.003; critic rates 0.01, 0.03, 0.1. The archived winner centres the grid but contributes no scores. Train afresh for 2,000 episodes with seeds 0–2, −1 voltage-boundary penalty and critic/target-critic action input divided by ten. Compare identical training draws by seed to the corrected six-filter reference.

Select the primary-bank mean winner (seed 41000); report bank 41001 separately. Both banks sample the training curve pool. Only after all 27 endpoints are validated, run the same twelve widths at their own winner with 10 fresh seeds per width (10–19). This separate driver does not modify the six-filter queue or its historical outputs.
