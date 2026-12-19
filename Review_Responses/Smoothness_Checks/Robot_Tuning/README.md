# Six-axis robot tuning

Open [the notebook](../PhyKAN_Forward_Kinematics.ipynb) or its HTML export for the analysis. The notebook uses the saved CSVs with NumPy, pandas and Matplotlib. Each row of test.csv covers one run, checkpoint and readout. Distances are Euclidean lengths in the stored XYZ units. MSE averages over poses and coordinates.

To repeat the experiment, use a fresh copy of this directory under Review_Responses/Smoothness_Checks in the PhyKAN repository. Omit the screen, paired and confirmation output directories for a fresh run. Completed training groups are skipped when their final filters and logs already exist. Use the original Six_axis_Robot_Noised data, lookup tables and PyTorch class. Training requires PyTorch with CUDA and Triton. Run these commands from Robot_Tuning.

```bash
python train.py
python validate.py
python confirm.py
python paired.py
python evaluate.py
python selection_check.py
```

The accelerated trainer batches three models on the GPU. The step counter and Adam state are checked during each run. validate.py checks the reference learning rate, graph replay, values, gradients, stability derivatives and nearest-cutoff lookup. evaluate.py runs on CPU using the original class, checks the validation choice and writes the score files. The logs contain per-model validation errors. The batch loss and stability columns are averages over the three models. The optional repeat_check.py compares short replays using the same seeds.

See [the protocol](protocol.md) for the fixed task, selection rule, extra paired check and reproducibility limits.
