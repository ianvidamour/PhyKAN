# Moving a trained PhyKAN onto the FPAA

**Aim.** Take a trained network and find board settings that give the same output. The network is not retrained, there
is no straight-through estimator, and the task is not run during the search.

## The system

```
          BOARD (allowed values only)            COMPUTER (any value)
input → frequency → filters → z = Σ gᵢ φᵢ(f) → u = γ (z − μ) / σ → next frequency
```

gᵢ is the gain of filter i and φᵢ its curve. μ and σ are the stored normalisation of the node. At the output, a bias
takes the place of μ.

Two filters:

- **Fixed sharpness:** the high-pass and low-pass pair of the submission. Its corner frequencies come from the two lists
  of the submission (`board_settings/`).
- **Adjustable sharpness (the main one now):** φ(f) = 1 / √(1 + Q² (f/c − c/f)²), with centre c and sharpness Q. We
  believe the band-pass biquad of the chip makes this curve; it has not been tried on the board. Its allowed values are
  calculated, not confirmed (see "What must be found out on the board").

## The algorithm

For each node, from the first layer to the last:

1. **Target.** Run the trained network on 400 typical states and store z.
2. **Stretch.** Multiply all gains into the node by one number m, so that the largest becomes 1.4. The computer divides z
   by m. The gain step of 0.01 is then small compared with every node's largest gain.
3. **Round** every setting to the nearest allowed value.
4. **Anneal.** Move one setting of one filter to a nearby allowed value and recalculate z from the filter curves. Keep the
   move if z follows the target better; early on, sometimes keep a worse one. 6,000 moves. A constant difference is
   ignored, because step 6 removes it.
5. **Measure.** Load the settings, sweep each filter and find its real gain, centre and Q (or corners). Anneal again with
   the real curves.
6. **Read the node** on the board for the same states, and correct the scale and mean of z in the computer.

## Results so far (simulation only)

CartPole networks with 13, 16 and 19 parameters, both filters. The table counts networks that never dropped the pole before
the transfer, and drop it at least once in 500 starts after it.

| Simulated board | Networks that now fall |
|---|---|
| Perfect, values only rounded | 81 of 688 |
| Perfect, steps 1 to 4 and 6 | 0 of 688 |
| With chip errors, settings only loaded | 56 of 347 |
| With chip errors, all steps | 0 of 347 |
| The same, 1 mV noise on every reading | 1 of 347 |
| The same, 3 mV | 13 of 347 |
| The same, 10 mV | 243 of 347 |

Chip errors, one standard deviation: 0.5% in frequency and 1% in gain (published for the previous chip), 1% in Q (assumed).
Step 5 is assumed to leave a tenth of each error. Slow drift is not simulated.

## What must be found out on the board

1. **Allowed values of the biquad.** Which centre, Q and gain does the design software really make? Here they are
   calculated from whole-number capacitors, with published equations for the previous chip (Baccigalupi and Liccardo,
   IMEKO TC4 2007).
2. **The two lists of the submission.** How were they made? Every value fits (4 MHz/π)·arctan(C1/(2·C2 + C1)), with C1 and
   C2 from 1 to 255, but this gives more values than the lists contain.
3. **Filters per chip.** How many biquads fit?
4. **Clocks.** Can some filters run at 1 or 2 MHz while others run at 4 MHz? At 4 MHz the centre cannot go below 8 kHz.
5. **One network.** Load the six filters of `example_settings.tsv`, sweep each one and compare it with the formula.
6. **Noise.** Hold one frequency and read the same node 100 times. The spread should be about 1 mV or less.
7. **Drift.** Repeat this an hour later. How far has the average moved?
8. **Voltage.** At what voltage do a filter and the sum start to distort?

## Connecting the real board

Only the class `SimulatedBoard` in `transfer.py` has to be replaced. The real one needs the same two functions:
`read_node`, which loads the settings of a layer and returns the node's sum for a list of frequencies, and `measure`,
which sweeps every filter and returns how far its real values are from the settings (1 means exact).

## The files

| File | What it does |
|---|---|
| `transfer.py` | the algorithm, for both filters, on a perfect board (steps 1 to 4 and 6) |
| `chip_errors.py` | all the steps on a simulated chip with errors |
| `chip_noise.py` | the same, with noise on every reading |
| `example_settings.py`, `example_settings.tsv` | one network: trained values, board values, capacitors, corrections |
| `summary.py` | prints the numbers of the table above from `results/` |
| `board_settings/` | the two lists of corner frequencies of the submission |

| `make_zip.sh` | packs the trained networks that the scripts read |

## Running it

The trained networks are not in git. They travel in `hardware_transfer.zip` (4.3 MB, 720 networks). From the main folder
of the repository:

1. Copy the zip into `zips/` and unpack it: `unzip -n zips/hardware_transfer.zip`
2. Build the trainer, which repeats the stored test of every network: `sh common/fast_trainer/build.sh`
3. Run a script, for example: `python hardware_transfer/transfer.py fixed 19 1 10 6`

Each script begins with the line that runs it.
