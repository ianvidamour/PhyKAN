"""The same two stages on graphics cards rented from Modal (modal.com), several at a time. From the repository:

    modal run robot_arm/cloud.py --what check       first: the checks of checks/agreement.py on a rented card, and the
                                                    time of the largest network, to know the cost before the rest
    modal run robot_arm/cloud.py --what choose      stage one, then choose.py on this computer
    modal run robot_arm/cloud.py --what measure     stage two, then compare.py on this computer

Every file is one job on one card. A finished job is kept on Modal (the volume robot-arm-results) and copied to
results/ here, so if the connection breaks, the same command continues and nothing is trained twice. After a change of
the code that changes the results, delete the volume: modal volume delete robot-arm-results
"""
import subprocess
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # the repository

CARD = "A10"                                    # the kind of card; its price per second is on modal.com/pricing
CARDS = 10                                      # cards at the same time; 10 is the limit of the free plan
HOURS = 12                                      # a job that takes longer is stopped

image = (modal.Image.debian_slim(python_version="3.13")
         .pip_install("torch==2.15.0", "numpy==2.5.4", "scipy==1.18.1")
         .add_local_python_source("common", "robot_arm"))
volume = modal.Volume.from_name("robot-arm-results", create_if_missing=True)
app = modal.App("robot-arm", image=image)


@app.function(gpu=CARD, cpu=2, timeout=HOURS * 3600, max_containers=CARDS, retries=2,
              volumes={"/results": volume})
def job(stage, size, model):
    """The content of one result file, as bytes."""
    from robot_arm.protocol import save
    from robot_arm.run import compute, path_of
    path = path_of(stage, size, model, Path("/results"))
    if not path.exists():
        save(path, compute(stage, model))
        volume.commit()
    return path.read_bytes()


@app.function(gpu=CARD, cpu=4, timeout=3600)
def check():
    from robot_arm.arm import data_set
    from robot_arm.checks import agreement
    from robot_arm.models import models
    from robot_arm.training import DEVICE, TOGETHER, train
    print("Runs on", DEVICE)
    agreement.main()
    data = [data_set(901)]                      # no stage uses this number
    for size in (2_000, 10_000):
        for model in models(size):
            if model.version not in ("q", "silu"):
                continue
            copies = [0] * TOGETHER, list(range(TOGETHER)), [0.003] * TOGETHER
            train(model, data, *copies, (0,), 100)                      # the first steps also build the program
            begin = time.time()
            train(model, data, *copies, (0,), 1_000)
            print(f"{model.name}: {time.time() - begin:.1f} s for 1,000 steps of {TOGETHER} networks", flush=True)


@app.local_entrypoint()
def main(what: str):
    if what == "check":
        check.remote()
        return
    from robot_arm.run import items_of, path_of
    here = Path(__file__).resolve().parent
    waiting = [(what, size, model) for size, model in items_of(what) if not path_of(what, size, model).exists()]
    print(f"{len(waiting)} files are left")
    jobs = {job.spawn(*item): item for item in waiting}
    for call, (stage, size, model) in jobs.items():
        path = path_of(stage, size, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        partial.write_bytes(call.get())
        partial.replace(path)
        print(f"{size} parameters, {model.name}: finished", flush=True)
    script = {"choose": "choose.py", "measure": "compare.py"}[what]
    subprocess.run([sys.executable, str(here / script)], check=True)
