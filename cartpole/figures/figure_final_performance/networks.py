"""The networks of this figure, in the order drawn. Read by extract_data.py and make_figure.py."""

BUDGET = 350_000          # the final performance: after the longest training
CRITICS = [64, 16, 8]     # width of the PPO critic's two hidden layers

# number of parameters: {network (cartpole/setups.py): the name written in the figure}
# Not drawn: "Sigmoid fixed 19", whose result lies outside the axis.
GROUPS = {
    "13": {"PhyKAN fixed 13": "PhyKAN, corner filter",
           "PhyKAN Q fixed 13": "PhyKAN, Q filter",
           "Sigmoid none 13": "Sigmoid, no normalisation",
           "Sigmoid mean only 13": "Sigmoid, mean only",
           "SiLU none 13": "SiLU, no normalisation",
           "SiLU mean only 13": "SiLU, mean only",
           "SiLU fixed 13": "SiLU, fixed scale"},
    "15\u201316": {"PhyKAN fixed 16": "PhyKAN, corner filter",
              "PhyKAN Q fixed 16": "PhyKAN, Q filter",
              "PhyKAN mean only 16": "PhyKAN, corner, mean only",
              "PhyKAN Q mean only 16": "PhyKAN, Q, mean only",
              "SiLU BN 15": "SiLU, batch norm."},
    "19": {"PhyKAN fixed 19": "PhyKAN, corner filter",
           "PhyKAN Q fixed 19": "PhyKAN, Q filter",
           "PhyKAN mean only 19": "PhyKAN, corner, mean only",
           "PhyKAN Q mean only 19": "PhyKAN, Q, mean only",
           "Sigmoid none 19": "Sigmoid, no normalisation",
           "Sigmoid mean only 19": "Sigmoid, mean only",
           "SiLU none 19": "SiLU, no normalisation",
           "SiLU mean only 19": "SiLU, mean only",
           "SiLU fixed 19": "SiLU, fixed scale",
           "ReLU none 19": "ReLU, no normalisation",
           "ReLU mean only 19": "ReLU, mean only",
           "ReLU fixed 19": "ReLU, fixed scale"},
    "23": {"SiLU BN 23": "SiLU, batch norm.",
           "ReLU BN 23": "ReLU, batch norm."},
}
