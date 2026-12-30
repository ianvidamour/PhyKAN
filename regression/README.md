# Training a deep PhyKAN

Does a PhyKAN with many hidden layers learn, and what normalisation does it need?

We train PhyKANs with 1 to 12 hidden layers on six functions, in three versions:

- **No normalisation.**
- **Mean subtracted.** The mean of the sum entering each hidden node is subtracted.
- **Mean subtracted, rescaled.** The fixed rule: the sum is also divided by its standard deviation and multiplied by 0.197 (`common/constants.py`).

![Test error against the number of hidden layers, 2 filters per connection](figures/figure_depth/outputs/figure_depth_2_filters.png)

![Test error against the number of hidden layers, 6 filters per connection](figures/figure_depth/outputs/figure_depth_6_filters.png)

Test error against the number of hidden layers, with 2 filters per connection (top) and 6 (bottom). An error of 1 (dotted line) means that the network learned nothing: it is no better than always answering the mean. Lines: median of 32 networks. Bands: the middle half of them.

## Results

- **Without normalisation, a PhyKAN with 12 hidden layers does not learn** any of the six functions.
- **With the mean subtracted and the sum rescaled, it learns all six.** The median error is at most 5% of that of always answering the mean.
- **Subtracting only the mean is not enough in deep networks.** With 12 hidden layers and 2 filters, the networks learn, but with a higher error than the fixed rule. With 6 filters, they learn little or nothing on five of the six functions.
- **Shallow networks do not need the rule.** With one hidden layer, rescaling often gives a higher error than subtracting only the mean. On the cosine map, networks with up to 4 hidden layers have the lowest error without normalisation.

## Method

For every function, number of hidden layers, version and number of filters:

1. **Choose the learning rate.** Ten networks are trained at each rate. The rate with the lowest median error on validation examples is chosen. While it is the lowest or the highest rate tried, the next one is tried too.
2. **Measure.** 32 new networks are trained at that rate and tested on new examples.

Every hidden layer has 5 nodes. Each network is trained on 128 examples, with 1000 Adam updates in batches of 32, and tested on 2048 examples. The three versions share the same examples, starting parameters and batches, so they are compared network by network.

## Files

| File | What it does |
|---|---|
| `run_regression.py` | trains all the networks; the settings are at the top |
| `functions.py` | the six functions |
| `figures/figure_depth/extract_data.py` | collects the test errors into one table |
| `figures/figure_depth/make_figure.py` | draws the two figures |
| `results/networks/` | the chosen rates (`choice.json`); the trained networks (`.npz`) are not in git |

Open a script and press Run, in this order: `run_regression.py`, `extract_data.py`, `make_figure.py`. A run can stop at any time; running it again continues. The figures can be drawn again from the table in git, without training.

The network, the filters and the normalisation come from `common/`. An earlier version of this study is in the git history (commit 299d832c).
