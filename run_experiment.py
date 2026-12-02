"""Measure a model's confidence from the terminal (the app's Measure tab does the same).

Usage:
    python run_experiment.py --model llama3.2:3b --n 150
    python run_experiment.py --fake --n 20      # pretend model, to test the pipeline

Stop with Ctrl + C at any time; run the same command again to continue.
"""
import argparse
import sys
import time

from calib.data import load_arc
from calib.models import FakeClient, ModelUnavailable, OllamaClient
from calib.runner import results_path, run


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="llama3.2:3b")
    p.add_argument("--n", type=int, default=150, help="number of questions")
    p.add_argument("--k", type=int, default=5, help="tries per question for the sampled method")
    p.add_argument("--fake", action="store_true", help="use a pretend model to test the pipeline")
    args = p.parse_args()

    client, name = (FakeClient(), "fake") if args.fake else (OllamaClient(args.model), args.model)
    path = results_path(name)
    start = time.time()

    def progress(i, n):
        if i % 10 == 0 or i == n:
            print(f"  {i}/{n} questions ({time.time() - start:.0f} s)")

    print(f"Model: {name}   Saving to: {path}")
    try:
        run(client, load_arc(args.n), path, k=args.k, on_progress=progress)
    except ModelUnavailable as err:
        sys.exit(f"Stopped: {err}")
    except KeyboardInterrupt:
        sys.exit("\nPaused. Run the same command again to continue.")
    print(f"Finished. Next: python analyze.py {path}")


if __name__ == "__main__":
    main()
