# YOLO Training Script (`main.py`)

This guide dissects how `scripts/main.py` orchestrates a full YOLOv8 training cycle, from downloading a Kaggle dataset to resuming partially completed runs. The emphasis is on describing **what happens in each stage, why the code is written the way it is, and how you can safely extend or customize the pipeline**.

---

## End-to-End Execution Timeline

The script progresses through the following checkpoints when you launch `python scripts/main.py ...`:

1. **Argument parsing (`main`)**  
   Builds an `argparse.ArgumentParser` and collects runtime configuration. Arguments are validated early—if the user passes both `--resume` and `--weights`, the script warns and favors `--resume` to prevent conflicting behaviors.

2. **Dataset acquisition (`download_dataset`)**  
   Calls `kagglehub.dataset_download(dataset_handle)` inside a try/except block. Any Kaggle authentication or network failure is logged, then re-raised so automated workflows surface a non-zero exit code instead of silently skipping training.

3. **Layout discovery (`detect_dataset_structure`)**  
   Walks the dataset directory to locate YOLO-style `images/` and `labels/` folders for the `train`, `val`/`valid`, and `test` splits. The search descends up to **three directory levels** (dataset root → immediate child → grandchild) because Kaggle archives often nest assets differently. When a deeper level contains the expected splits, the function updates `dataset_path` to that nested directory so downstream steps operate relative to the correct root.

4. **YAML synthesis (`create_yaml`)**  
   Generates `<dataset>.yaml` with the discovered folder structure, class count (`--nc`), and class labels (`--names`). All image/label paths are written as *relative* paths from the dataset root, which is the format Ultralytics expects when `YOLO.train` receives a dataset YAML file.

5. **Training dispatch (`train_model`)**  
   Delegates to Ultralytics' API in one of three modes:
   - **Resume**: Validates that `runs/train/<name>/weights/last.pt` exists, loads the checkpoint, and calls `YOLO(...).train(resume=True)`. If Ultralytics signals the run already finished its scheduled epochs, the script raises a friendly error instructing the user to switch to `--weights` to continue fine-tuning.
   - **Custom weights**: Loads a user-specified checkpoint (via `--weights`) and starts training with `exist_ok=True`, allowing repeated experimentation inside the same run directory.
   - **Fresh start**: Instantiates the default `yolov8m.pt` weights and trains from scratch using the YAML file.

6. **Completion & error propagation**  
   Successful runs log `"Training completed successfully"`. Any exception bubbles up (after being logged) so CI systems, notebooks, or shell sessions can detect failures without guessing from partial console output.

If `--resume` is supplied, steps 2–4 are skipped entirely after the checkpoint sanity checks.

---

## Deep Dive into Core Helpers

### `download_dataset(dataset_handle)`
- Wraps `kagglehub.dataset_download` to obtain the local extraction directory.
- Emits an INFO-level log with the final download path—useful when Kaggle returns hashed directories such as `/root/.cache/kagglehub/datasets/...`.
- On failure, logs the error message and re-raises the exception, preserving the original stack trace for debugging.

### `detect_dataset_structure(dataset_path)`
- Initializes a `paths` dictionary keyed as `train_images`, `train_labels`, `val_images`, etc. The mapping determines what ultimately goes into `data.yaml`.
- Iterates over the immediate children of `dataset_path`, looking for `train`, `valid`, or `test` directories. The function normalizes `valid` → `val` to match Ultralytics naming conventions.
- If the top-level scan finds nothing, the function dives one level deeper (children of each subdirectory) and finally two levels deeper (grandchildren) while logging each search attempt (`Detected subdirs...`, `Checking inner subdirs...`).
- When a match is found at a deeper level, `dataset_path` is reassigned to that nested folder before returning. This keeps the relative paths in the YAML file short and accurate.
- The function returns a tuple `(paths, dataset_path)`. Callers must handle the case where `paths` is empty—`main` raises a `ValueError` to inform the user that the dataset does not follow expected YOLO conventions.

### `create_yaml(dataset_path, paths, nc, names)`
- Constructs a dictionary containing:
  - `path`: the resolved dataset root (possibly updated by `detect_dataset_structure`).
  - `train`, `val`, `test`: relative `images/` directory paths if they were detected; empty strings otherwise so Ultralytics will ignore missing splits.
  - `nc`: numeric class count passed via `--nc`.
  - `names`: list of class names derived from the comma-separated `--names` argument.
- Uses `yaml.dump` to write the configuration to `<dataset_basename>.yaml` in the current working directory. This mirrors Ultralytics CLI behavior and keeps each dataset’s config adjacent to the run script.
- Returns the YAML filepath so `train_model` can supply it directly to Ultralytics.

### `train_model(...)`
- Accepts the YAML path (or `None` in resume mode), standard training hyperparameters, plus optional `weights` and `resume` flags.
- **Resume branch**:
  - Computes `checkpoint_path` (`<project>/<name>/weights/last.pt`) and verifies it exists before attempting a resume.
  - Loads the checkpoint with `YOLO(checkpoint_path)` and calls `.train(resume=True)`, letting Ultralytics reuse stored `train_args`.
  - Catches an `AssertionError` indicating the run is already complete and transforms it into a descriptive `ValueError`. This prevents users from accidentally re-running finished experiments without explicitly opting in via `--weights`.
- **Weights branch**:
  - Logs the weight path and launches training with the provided YAML file and hyperparameters.
  - Sets `exist_ok=True` so repeated runs do not crash when the `runs/train/<name>` directory already exists.
- **Fresh branch**:
  - Loads the standard `yolov8m.pt` checkpoint bundled with Ultralytics.
  - Passes the same training hyperparameters as the weights branch.
- Returns the `results` object from Ultralytics, enabling programmatic consumers to inspect metrics, even though the CLI usage in this repository simply discards it.

### `main()`
- Converts the comma-separated `--names` string into a Python list (`[n.strip() for n in args.names.split(',')]`).
- Guards against conflicting resume/fine-tune requests by nullifying `args.weights` when both flags are provided.
- When resuming, performs a **pre-flight checkpoint inspection**: if Ultralytics exposes `epoch` and `train_args` metadata, the script checks whether the recorded epoch already meets or exceeds the target epoch count. If so, it prints a multi-line notice explaining why resume was skipped and how to continue training properly.
- Wraps the entire workflow in a `try/except` block to guarantee that any failure is logged before being re-raised.

---

## Command-Line Reference

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--dataset` | ✅ | — | Kaggle dataset handle (`owner/dataset-name`). Passed straight to `kagglehub`. |
| `--nc` | ✅ | — | Number of object classes. Written to the YAML file. |
| `--names` | ✅ | — | Comma-separated class names. Trimmed and converted to a Python list. |
| `--epochs` | ❌ | `60` | Target training epochs forwarded to Ultralytics. |
| `--imgsz` | ❌ | `512` | Image size (square) used during training. |
| `--batch` | ❌ | `32` | Batch size. |
| `--device` | ❌ | `'0'` | Device string (GPU index or `cpu`). |
| `--project` | ❌ | `'runs/train'` | Root directory for experiment outputs (mirrors Ultralytics CLI). |
| `--name` | ❌ | `'yolo_train'` | Experiment subdirectory name under `project`. |
| `--weights` | ❌ | `None` | Path to custom weights for fine-tuning. Ignored if `--resume` is also provided. |
| `--resume` | ❌ | `False` | Resume training from `last.pt` in the chosen project/name directory. |

The minimal command requires `--dataset`, `--nc`, and `--names`. All other flags tune Ultralytics hyperparameters or control output locations.

---

## Dataset Expectations

The downloader leaves the dataset wherever Kaggle stores its cache (commonly under `~/.cache/kagglehub/datasets/...`). Regardless of the exact path, `detect_dataset_structure` expects a YOLO-compatible layout containing matching `images/` and `labels/` folders. Valid examples include:

```
my_dataset/
└── train/
    ├── images/
    └── labels/
```

```
my_dataset/
└── archive/
    └── version1/
        ├── train/
        │   ├── images/
        │   └── labels/
        ├── valid/
        │   ├── images/
        │   └── labels/
        └── test/
            ├── images/
            └── labels/
```

Mixed-case names (`Train`, `Val`, etc.) and unconventional split names are **not** normalized by the script; they must already match `train`, `val`/`valid`, or `test` for discovery to succeed.

---

## Resume Safety Nets

- Before skipping dataset preparation, the script ensures `last.pt` exists and emits a helpful error if it does not (common when users forget to run an initial training pass).
- After loading the checkpoint, the optional metadata inspection prevents users from wasting compute by resuming a run that already hit its target epochs. The script explains how to continue training (switch to `--weights`) instead of silently exiting.
- Any exception inside Ultralytics’ resume flow is re-raised, preserving context for debugging.

---

## Extending the Pipeline

1. **Add preprocessing or augmentation**  
   Insert additional steps between `download_dataset` and `create_yaml`. Because `main` already stores the dataset root returned by `detect_dataset_structure`, you can safely manipulate files in that directory before YAML creation.

2. **Support custom dataset layouts**  
   Modify `detect_dataset_structure` to recognize new split names or deeper nesting. Ensure you keep returning both the `paths` dictionary and the resolved `dataset_path` so `create_yaml` remains accurate.

3. **Expose more Ultralytics knobs**  
   Add new `parser.add_argument` calls in `main`, then pass the values through to `train_model` and `YOLO.train`. The helper already forwards `epochs`, `imgsz`, `batch`, `device`, `project`, and `name`, so it’s straightforward to extend.

4. **Integrate experiment tracking**  
   Wrap `train_model` calls with custom logging (e.g., Weights & Biases) or inject callbacks by subclassing Ultralytics’ trainer classes. Because `train_model` returns the `results` object, you can capture metrics right after training completes.

5. **Automate inference after training**  
   Chain the script with `scripts/inference.py` by reading the returned `results.save_dir` (from Ultralytics) and feeding `best.pt` into the inference utility.

Whenever you add new functionality, follow the existing logging style (INFO-level, timestamped) to keep console output cohesive.

---

## Troubleshooting Checklist

- **Kaggle authentication errors**: Make sure `kaggle.json` credentials are configured before invoking the script; otherwise `download_dataset` will log an error and abort early.
- **Missing splits**: If you see `ValueError: No standard train/val/test structure found`, inspect the extracted dataset layout and adjust `detect_dataset_structure` or reorganize files to match YOLO expectations.
- **Resume warnings**: When `--resume` prints that training already completed, re-run with `--weights <path_to_last.pt>` and increase `--epochs` if you need additional fine-tuning.
- **CUDA device selection**: Pass `--device cpu` for CPU-only environments or `--device 0,1` to use multiple GPUs, exactly as Ultralytics expects.

---

By understanding these mechanics, you can confidently adapt `scripts/main.py` to new datasets, integrate custom preprocessing, or automate larger training workflows without treating the YOLO helper as a black box.
