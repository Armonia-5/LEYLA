"""Worker script for incremental DScribe SOAP kernel novelty filtering."""

from __future__ import annotations

import argparse
import os
from typing import Any

import numpy as np

from leyla.core.config import load_config


def set_box_size(structures, box_size) -> None:
    """Set the periodic box size for all structures."""
    for structure in structures:
        structure.set_cell(box_size)
        structure.set_pbc(True)


def soap_matrix(soap_obj, configurations, centers_list):
    """Compute SOAP descriptor matrix, ensuring 2D output shape."""
    if not isinstance(configurations, list):
        configurations = [configurations]

    soap_vec = soap_obj.create(configurations, centers_list)
    if soap_vec.ndim == 1:
        return soap_vec.reshape(1, -1)

    return soap_vec


def save_selected_structures(filename: str, structures) -> None:
    """Save selected structures incrementally (append if output already exists)."""
    from ase.io import write

    if os.path.exists(filename):
        write(filename, structures, append=True)
    else:
        write(filename, structures)


def compute_soap_kernel_for_new_structures(cfg_step: dict[str, Any]) -> None:
    """Filter novel structures via normalized SOAP dot-product kernel raised to `zeta`."""
    from ase.io import read
    from dscribe.descriptors import SOAP

    training_data_file = cfg_step["training_data_file"]
    new_data_file = cfg_step["new_data_file"]
    output_file = cfg_step["output_file"]
    progress_file = cfg_step["progress_file"]

    training_index = cfg_step.get("training_index", "0:1")
    new_data_index = cfg_step.get("new_data_index", "::2")

    zeta = cfg_step["zeta"]
    threshold = cfg_step["threshold"]

    box_size = cfg_step["box_size"]
    centers = cfg_step["centers"]

    soap = SOAP(
        species=cfg_step["species"],
        periodic=True,
        r_cut=cfg_step["r_cut"],
        n_max=cfg_step["n_max"],
        l_max=cfg_step["l_max"],
        average=cfg_step["average"],
        sparse=cfg_step["sparse"],
    )

    training_structures = read(training_data_file, format="extxyz", index=training_index)
    new_structures = read(new_data_file, format="extxyz", index=new_data_index)

    set_box_size(training_structures, box_size)
    set_box_size(new_structures, box_size)

    if os.path.exists(progress_file):
        with open(progress_file, "r", encoding="utf-8") as handle:
            last_processed = int(handle.read().strip())
        print(f"Resuming from structure {last_processed + 1}")
    else:
        last_processed = -1

    train_soap = soap_matrix(soap, training_structures, [centers] * len(training_structures))
    train_norms = np.linalg.norm(train_soap, axis=1).reshape(-1, 1)
    train_soap_norm = train_soap / train_norms

    for idx, structure in enumerate(new_structures):
        if idx <= last_processed:
            continue

        v_new = soap_matrix(soap, [structure], [centers])[0]
        v_new_norm = v_new / np.linalg.norm(v_new)

        kernel_vector = np.power(np.dot(train_soap_norm, v_new_norm), zeta)
        max_kernel_value = np.max(kernel_vector)

        print(f"Kernel values for new structure {idx + 1}:")
        for j, value in enumerate(kernel_vector):
            print(f"  Kernel with training structure {j + 1}: {value:.4f}")

        if max_kernel_value < threshold:
            print(f"Structure {idx + 1} selected (max kernel value: {max_kernel_value:.4f})\n")
            save_selected_structures(output_file, [structure])

            training_structures.append(structure)
            train_soap_norm = np.vstack([train_soap_norm, v_new_norm])
        else:
            print(f"Structure {idx + 1} not selected (max kernel value: {max_kernel_value:.4f})\n")

        with open(progress_file, "w", encoding="utf-8") as handle:
            handle.write(str(idx))

    print("All structures processed.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SOAP Filter for LEYLA")
    parser.add_argument(
        "--config", type=str, default="leyla_config.yaml", help="Path to config YAML file"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    compute_soap_kernel_for_new_structures(cfg["blocks"]["soap_filter"])


if __name__ == "__main__":
    main()
