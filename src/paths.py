"""Path helpers shared by evaluation, plotting, the protocol script and analyze_runs.sh.

The results folder MIRRORS the runs folder:

    runs/experiments/dim2/cbf_adaptive/seed0/model.pt   (written by training)
    results/experiments/dim2/cbf_adaptive/seed0/        (per-run evaluation + trajectory figures)
    results/experiments/dim2/                           (figures that compare all methods of dim2)

    runs/protocol/dim2/sparse_only/seed0/model.pt
    results/protocol/dim2/sparse_only/seed0/
    results/protocol/dim2/                              (protocol report + comparison figures)

Command-line use (this is what analyze_runs.sh calls):
    python -m src.paths mirror      runs/protocol/dim2   # -> results/protocol/dim2
    python -m src.paths checkpoints runs/protocol        # -> every model.pt below that folder
    python -m src.paths dim-dirs    runs                 # -> "<runs_dir>\\t<space_dim>\\t<dim folder>" lines
"""
import argparse
import os
import re

RUNS_ROOT = "runs"
RESULTS_ROOT = "results"
DIMENSION_FOLDER_PATTERN = re.compile(r"^dim(\d+)$")


def results_directory_for(runs_path, runs_root=RUNS_ROOT, results_root=RESULTS_ROOT):
    """Map a folder inside runs/ to the mirrored folder inside results/.

    Args:
        runs_path: str. A folder (or file) below runs_root, e.g. "runs/protocol/dim2".
        runs_root: str. Root of the training outputs.
        results_root: str. Root of the evaluation / visualization outputs.

    Returns:
        str. results_root joined with the path of runs_path relative to runs_root, e.g.
        "results/protocol/dim2". A path outside runs_root is placed under results_root/other/
        using its last three folder names, so nothing is ever written outside results_root.
    """
    relative_path = os.path.relpath(os.path.abspath(runs_path), os.path.abspath(runs_root))
    if relative_path == ".":
        return results_root
    if relative_path.startswith(".."):
        outside_parts = [part for part in os.path.abspath(runs_path).split(os.sep) if part][-3:]
        return os.path.join(results_root, "other", *outside_parts)
    return os.path.normpath(os.path.join(results_root, relative_path))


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


def find_checkpoints(root):
    """Find every trained model below a folder.

    Args:
        root: str. Folder to search (or the path of a model.pt itself).

    Returns:
        list[str]. Sorted paths of all files named model.pt.
    """
    if os.path.isfile(root):
        return [root] if os.path.basename(root) == "model.pt" else []
    checkpoints = []
    for folder, _subfolders, file_names in os.walk(root):
        if "model.pt" in file_names:
            checkpoints.append(os.path.join(folder, "model.pt"))
    return sorted(checkpoints)


def find_dimension_directories(root):
    """Find the dim<N> folders that hold the <method>/seed*/ run folders.

    A folder named dim<N> that is root itself, or lies below root, is returned. If root lies
    inside a dim<N> folder (for example a single seed folder) nothing is returned, because
    figures that compare methods need the whole dim<N> folder.

    Args:
        root: str. Folder to search, e.g. "runs", "runs/protocol" or "runs/protocol/dim2".

    Returns:
        list[tuple[str, int, str]]. One (runs_dir, space_dim, dimension_folder) per dim<N>
        folder, where runs_dir is the folder that contains dim<N> (what plotting expects as
        --runs_dir). Sorted by path.
    """
    found = []
    root_match = DIMENSION_FOLDER_PATTERN.match(os.path.basename(os.path.normpath(root)))
    if root_match:
        found.append((os.path.dirname(os.path.normpath(root)) or ".", int(root_match.group(1)),
                      os.path.normpath(root)))
        return found
    for folder, subfolders, _file_names in os.walk(root):
        for subfolder in list(subfolders):
            match = DIMENSION_FOLDER_PATTERN.match(subfolder)
            if match:
                found.append((os.path.normpath(folder), int(match.group(1)),
                              os.path.normpath(os.path.join(folder, subfolder))))
                subfolders.remove(subfolder)  # do not descend into dim<N>
    return sorted(found, key=lambda entry: entry[2])


def main():
    """Command-line entry point used by analyze_runs.sh (see the module docstring).

    Args:
        None (reads the command line).

    Returns:
        None. Prints one result per line.
    """
    parser = argparse.ArgumentParser(description="Path helpers for runs/ and results/")
    parser.add_argument("command", choices=["mirror", "checkpoints", "dim-dirs", "run-name"])
    parser.add_argument("path")
    arguments = parser.parse_args()
    if arguments.command == "mirror":
        print(results_directory_for(arguments.path))
    elif arguments.command == "run-name":
        print(derive_run_name(arguments.path))
    elif arguments.command == "checkpoints":
        for checkpoint in find_checkpoints(arguments.path):
            print(checkpoint)
    else:
        for runs_dir, space_dim, dimension_folder in find_dimension_directories(arguments.path):
            print(f"{runs_dir}\t{space_dim}\t{dimension_folder}")


if __name__ == "__main__":
    main()
