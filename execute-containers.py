import atexit
import contextlib
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import ase.io
from ase import Atoms
from rich import print as rprint

# Track copied basis, potential, and input targets for cleanup
_copied_targets: list[Path] = []

logger = logging.getLogger(__name__)


def cleanup_tempdir(path: str):
    with contextlib.suppress(Exception):
        shutil.rmtree(path)


def cleanup_copied():
    for target in _copied_targets:
        try:
            if Path(target).is_dir():
                shutil.rmtree(target)
            elif Path(target).is_file():
                Path(target).unlink()
            rprint(f"Removed copied item: {target}")
        except Exception:
            logger.exception("Exception occurred")


atexit.register(cleanup_copied)


def _signal_cleanup(_signum, _frame):
    cleanup_copied()
    sys.exit(1)


for sig in (signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, _signal_cleanup)


def build_docker_image(tag: str, dockerfile: str, context: str):
    rprint(f"Building podman image '{tag}'...")
    podman = shutil.which("podman")
    if podman is None:
        raise RuntimeError("podman not found in PATH")

    subprocess.run(
        ["podman", "build", "-t", tag, "--file", dockerfile, context],
        check=True,
    )
    rprint(f"Image '{tag}' built successfully.")


def build_cp2k_image():
    build_docker_image("cp2k-runner", "cp2k.dockerfile", ".")


def find_xyz_files(root_dir: Path) -> list[Path]:
    xyz_files: list[Path] = []
    for dirpath, _, filenames in os.walk(root_dir):
        if ".venv" in dirpath or "site-packages" in dirpath:
            continue
        for fname in filenames:
            if fname.lower().endswith(".xyz"):
                xyz_files.append(Path(dirpath) / fname)
    return xyz_files


def load_atoms_from_file(file_path: str) -> Atoms:
    return ase.io.read(file_path)


def process_xyz_structures(base_dir: Path) -> dict[str, dict[str, object]]:
    """
    Loads XYZ structures and ensures at least 10 Å vacuum in z.

    Returns a mapping from rel-paths to dicts containing:
      - atoms: the ASE Atoms object
      - cell_extents: (a, b, c) as the actual extents in x, y, z
    """
    target_vacuum = 10.0
    structures: dict[str, dict[str, object]] = {}

    for path in find_xyz_files(base_dir):
        atoms = load_atoms_from_file(path)
        pos = atoms.get_positions()

        # 1) Compute the raw slab extents in x, y, z
        x_min, x_max = pos[:, 0].min(), pos[:, 0].max()
        y_min, y_max = pos[:, 1].min(), pos[:, 1].max()
        z_min, z_max = pos[:, 2].min(), pos[:, 2].max()
        slab_x = x_max - x_min
        slab_y = y_max - y_min
        slab_thickness = z_max - z_min
        current_cell_z = atoms.get_cell()[2][2]
        # Determine if we need to add vacuum
        if current_cell_z < slab_thickness + target_vacuum:
            atoms.center(vacuum=target_vacuum, axis=2)
        else:
            atoms.center(axis=2)

        # 3) For a and b, we take the slab extents directly:
        a = slab_x
        b = slab_y
        c = atoms.get_cell()[2][2]

        rel = os.path.relpath(path, base_dir)
        structures[rel] = {
            "atoms": atoms,
            "cell_extents": (a, b, c),
        }

        types = sorted(set(atoms.get_chemical_symbols()))
        rprint(
            f"Loaded {rel}: types={types}, extents=(a={a:.3f}, b={b:.3f}, c={c:.3f}) Å",
        )

    return structures


def available_cpu_cores() -> int:
    """Returns the number of CPU cores available to the current process."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, NotImplementedError):
        return os.cpu_count() or 1


def cp2k_cores_quarter() -> int:
    """Returns one quarter of the available CPU cores (rounded down, min=1)."""
    total = available_cpu_cores()
    return max(total // 4, 1)


def run_cp2k_for_structure(folder: Path, image_name: str):
    """
    Launches a CP2K podman container for the given structure folder.

    Uses one quarter of available cores for MPI ranks, and 2 OMP threads per rank.

    Wraps the mpirun + cp2k invocation in bash -c so that wildcards expand inside the container.
    """
    mpi_ranks = cp2k_cores_quarter()
    omp_threads = 1
    struct_name = Path(folder).name or "structure"
    # Build the command string for bash
    inner_cmd = (
        f"mpirun -bind-to none -np {mpi_ranks} -x OMP_NUM_THREADS={omp_threads} "
        "cp2k -i /mnt/*.inp -o /mnt/" + struct_name + ".out"
    )
    cmd = [
        "podman",
        "run",
        "--rm",
        "--shm-size=1g",
        "-v",
        f"{folder}:/mnt",
        "-u",
        f"{os.getuid()}:{os.getgid()}",
        image_name,
        "bash",
        "-c",
        inner_cmd,
    ]
    rprint(
        f"Running CP2K for {struct_name}: MPI ranks={mpi_ranks}, OMP threads={omp_threads}...",
    )
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        rprint(f"[red]⚠️  CP2K failed for {struct_name} (exit code {e.returncode})[/]")
        # you could also capture stdout/stderr via subprocess.run(..., capture_output=True)
    else:
        rprint(f"[green]✔ CP2K finished successfully for {struct_name}[/]")


def copy_contents(src_dir: Path, dest_dir: Path):
    """Copy all items from src_dir into dest_dir, tracking for cleanup."""
    for item in src_dir.iterdir():
        src = item
        dst = dest_dir / item.name
        if src.is_dir():
            if Path(dst).exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            try:
                if src.resolve() == dst.resolve():
                    rprint(
                        f"Skipping copy — source and destination are the same: {src}"
                    )
                    return
            except FileNotFoundError:
                # resolve() can raise if either doesn't exist; ignore in that case
                pass
            shutil.copy2(src, dst)
        _copied_targets.append(dst)


def copy_support_files(base_dir: Path, basis_dir: Path, pot_dir: Path, input_dir: Path):
    """Copy basis, potentials, and input files into each structure folder."""
    for path in find_xyz_files(base_dir):
        folder = Path(path).parent
        for src_dir, name in [
            (basis_dir, ".basis"),
            (pot_dir, ".potentials"),
            (input_dir, ".input"),
        ]:
            if Path(src_dir).is_dir():
                copy_contents(src_dir, folder)
                rprint(f"Copied {name} contents to {folder}")


def customize_input_files(
    folder: Path,
    atoms: Atoms,
    cell_lengths: tuple[float, float, float],
    input_filenames: list[Path],
    xyz_name: str,
):
    """Update &CELL, &KIND, and &FIXED_ATOMS sections in each input file."""
    symbols = set(atoms.get_chemical_symbols())
    a, b, c = cell_lengths
    cell_block = [
        "    &CELL",
        f"      ABC {a} {b} {c}",
        "      ALPHA_BETA_GAMMA 90.0000000 90.0000000 90.0000000",
        "      MULTIPLE_UNIT_CELL 1 1 1",
        "      PERIODIC XYZ",
        "    &END CELL",
    ]
    pattern_cell = re.compile(r"    &CELL[\s\S]*?    &END CELL", re.MULTILINE)
    pattern_kind = re.compile(r"    &KIND\s+(\w+)[\s\S]*?    &END KIND", re.MULTILINE)
    pattern_fixed = re.compile(
        r"    &FIXED_ATOMS[\s\S]*?    &END FIXED_ATOMS",
        re.MULTILINE,
    )
    pattern_topo = re.compile(r"    &TOPOLOGY[\s\S]*?    &END TOPOLOGY", re.MULTILINE)
    topo_block = [
        "    &TOPOLOGY",
        "      &CENTER_COORDINATES .TRUE.",
        "      &END CENTER_COORDINATES",
        "      COORD_FILE_FORMAT XYZ",
        f"      COORD_FILE_NAME {xyz_name}",
        "      MULTIPLE_UNIT_CELL 1 1 1",
        "    &END TOPOLOGY",
    ]

    symbols_metal = {s for s in symbols if s not in ["H", "O", "C", "N"]}
    positions = atoms.get_positions()
    fixed_indices = []
    for sym in symbols_metal:
        idxs = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == sym]
        z_vals = [(i, positions[i][2]) for i in idxs]
        if not z_vals:
            continue
        max_z = max(z for _, z in z_vals)
        tol = 1
        for i, z in z_vals:
            if z < max_z - tol:
                fixed_indices.append(i + 1)
    fixed_indices = sorted(set(fixed_indices))
    rprint(fixed_indices)
    fixed_block = [
        "    &FIXED_ATOMS",
        "      COMPONENTS_TO_FIX XYZ",
        "      LIST " + " ".join(map(str, fixed_indices))
        if fixed_indices
        else "      LIST",
        "    &END FIXED_ATOMS",
    ]

    for fname in input_filenames:
        path = Path(folder) / fname.name
        if not Path(path).is_file():
            continue
        text = path.read_text(encoding="utf-8")
        updated = pattern_cell.sub("\n".join(cell_block), text)

        def kind_filter(match):
            return match.group(0) if match.group(1) in symbols else ""

        updated = pattern_kind.sub(kind_filter, updated)
        if pattern_fixed.search(updated):
            updated = pattern_fixed.sub("\n".join(fixed_block), updated)
        else:
            updated = updated.replace(
                "&END GLOBAL",
                "\n" + "\n".join(fixed_block) + "\n&END GLOBAL",
            )
        updated = pattern_topo.sub("\n".join(topo_block), updated)
        path.write_text(updated, encoding="utf-8")
        rprint(f"Customized CELL, KIND, and FIXED_ATOMS in {path}")


def main():
    base_dir = Path(Path(__file__).parent).resolve()
    basis_dir = Path(base_dir) / ".basis"
    pot_dir = Path(base_dir) / ".potentials"
    input_dir = Path(base_dir) / ".input"
    input_filenames: list[Path] = (
        list(input_dir.iterdir()) if input_dir.is_dir() else []
    )
    build_cp2k_image()

    rprint("Processing .xyz structure files...")
    structures = process_xyz_structures(base_dir)
    rprint(f"Processed {len(structures)} XYZ structures.")

    copy_support_files(base_dir, basis_dir, pot_dir, input_dir)

    for rel, data in structures.items():
        folder = Path(base_dir) / Path(rel).parent
        xyz_name = Path(rel).name
        atoms = data["atoms"]
        a, b, c = data["cell_extents"]
        customize_input_files(folder, atoms, (a, b, c), input_filenames, xyz_name)
        # run CP2K calculation
        run_cp2k_for_structure(folder, "cp2k-runner")


if __name__ == "__main__":
    main()
