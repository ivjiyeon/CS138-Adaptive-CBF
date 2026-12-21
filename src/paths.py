"""Per-checkpoint outputs stay with the corresponding run."""
import os


def results_directory_for(runs_path):
    return os.fspath(runs_path)


def derive_run_name(checkpoint_path):
    """Build a short run name from a checkpoint path (used in file names and titles).

    Example: runs/experiments/dim2/cbf_adaptive/seed0/model.pt -> "dim2_cbf_adaptive_seed0".

    Args:
        checkpoint_path: str. Path of the saved model.pt.

    Returns:
        str. The last three folder names of the checkpoint's directory joined by underscores.
    """
    run_directory = os.path.dirname(os.path.abspath(checkpoint_path))
    directory_parts = [part for part in run_directory.split(os.sep) if part][-3:]
    return "_".join(directory_parts)
