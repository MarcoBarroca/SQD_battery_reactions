#!/usr/bin/env python3

# This code is a Qiskit project.
#
# (C) Copyright IBM 2024.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

# Reminder: update the RST file in docs/apidocs when adding new interfaces.
"""Functions for performing self-consistent configuration recovery."""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Sequence

import numpy as np


def post_select_by_hamming_weight(
    bitstring_matrix: np.ndarray, *, hamming_right: int, hamming_left: int
) -> np.ndarray:
    """Post-select bitstrings based on the hamming weight of each half.

    Args:
        bitstring_matrix: A 2D array of ``bool`` representations of bit
            values such that each row represents a single bitstring
        hamming_right: The target hamming weight of the right half of bitstrings
        hamming_left: The target hamming weight of the left half of bitstrings

    Returns:
        A mask signifying which samples (rows) were selected from the input matrix.

    """
    if hamming_left < 0 or hamming_right < 0:
        raise ValueError("Hamming weights must be non-negative integers.")
    num_bits = bitstring_matrix.shape[1]

    # Find the bitstrings with correct hamming weight on both halves
    up_keepers = np.sum(bitstring_matrix[:, num_bits // 2 :], axis=1) == hamming_right
    down_keepers = np.sum(bitstring_matrix[:, : num_bits // 2], axis=1) == hamming_left
    correct_bs_mask = np.array(np.logical_and(up_keepers, down_keepers))

    return correct_bs_mask


def recover_configurations(
    bitstring_matrix: np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    avg_occupancies: tuple[np.ndarray, np.ndarray],
    num_elec_a: int,
    num_elec_b: int,
    rand_seed: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine bitstrings based on average orbital occupancy and a target hamming weight.

    This function refines each bit in isolation in an attempt to transform the Hilbert space
    represented by the input ``bitstring_matrix`` into a space closer to that which supports
    the ground state.

    .. note::

        This function makes the assumption that bit ``i`` represents the spin-down orbital
        corresponding to the spin-up orbital in bit ``i + N`` where ``N`` is the number of
        spatial orbitals and ``i < N``.

    Args:
        bitstring_matrix: A 2D array of ``bool`` representations of bit
            values such that each row represents a single bitstring
        probabilities: A 1D array specifying a probability distribution over the bitstrings
        avg_occupancies: A length-2 tuple of arrays holding the mean occupancy of the spin-up
            and spin-down orbitals, respectively. The occupancies should be formatted as:
            ``(array([occ_a_0, ..., occ_a_N]), array([occ_b_0, ..., occ_b_N]))``
        num_elec_a: The number of spin-up electrons in the system.
        num_elec_b: The number of spin-down electrons in the system.
        rand_seed: A seed for controlling randomness

    Returns:
        A refined bitstring matrix and an updated probability array.

    References:
        [1]: J. Robledo-Moreno, et al., `Chemistry Beyond Exact Solutions on a Quantum-Centric Supercomputer <https://arxiv.org/abs/2405.05068>`_,
             arXiv:2405.05068 [quant-ph].
    """
    rng = np.random.default_rng(rand_seed)

    occ_dims = len(np.array(avg_occupancies).shape)
    if occ_dims == 1:
        warnings.warn(
            "Passing avg_occupancies as a 1D array is deprecated. Pass a length-2 tuple containing the spin-up and spin-down occupancies respectively.",
            DeprecationWarning,
            stacklevel=2,
        )
        norb = bitstring_matrix.shape[1] // 2
        avg_occupancies = (np.flip(avg_occupancies[norb:]), np.flip(avg_occupancies[:norb]))

    if num_elec_a < 0 or num_elec_b < 0:
        raise ValueError("The numbers of electrons must be specified as non-negative integers.")

    corrected_dict: defaultdict[str, float] = defaultdict(float)
    occs_array = np.flip(avg_occupancies).flatten()

    for bitstring, freq in zip(bitstring_matrix, probabilities):
        bs_corrected = _bipartite_bitstring_correcting(
            bitstring,
            occs_array,
            num_elec_a,
            num_elec_b,
            rng=rng,
        )
        bs_str = "".join("1" if bit else "0" for bit in bs_corrected)
        corrected_dict[bs_str] += freq

    bs_mat_out = np.array([[bit == "1" for bit in bs] for bs in corrected_dict])
    freqs_out = np.array([f for f in corrected_dict.values()])
    freqs_out = np.abs(freqs_out) / np.sum(np.abs(freqs_out))

    return bs_mat_out, freqs_out


def recover_configurations_bcast(
    bitstring_matrix: np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    avg_occupancies: tuple[np.ndarray, np.ndarray],
    num_elec_a: int,
    num_elec_b: int,
    rand_seed: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine bitstrings based on average orbital occupancy and a target hamming weight.

    This function refines each bit in isolation in an attempt to transform the Hilbert space
    represented by the input ``bitstring_matrix`` into a space closer to that which supports
    the ground state.

    .. note::

        This function makes the assumption that bit ``i`` represents the spin-down orbital
        corresponding to the spin-up orbital in bit ``i + N`` where ``N`` is the number of
        spatial orbitals and ``i < N``.

    Args:
        bitstring_matrix: A 2D array of ``bool`` representations of bit
            values such that each row represents a single bitstring
        probabilities: A 1D array specifying a probability distribution over the bitstrings
        avg_occupancies: A length-2 tuple of arrays holding the mean occupancy of the spin-up
            and spin-down orbitals, respectively. The occupancies should be formatted as:
            ``(array([occ_a_0, ..., occ_a_N]), array([occ_b_0, ..., occ_b_N]))``
        num_elec_a: The number of spin-up electrons in the system.
        num_elec_b: The number of spin-down electrons in the system.
        rand_seed: A seed for controlling randomness

    Returns:
        A refined bitstring matrix and an updated probability array.

    References:
        [1]: J. Robledo-Moreno, et al., `Chemistry Beyond Exact Solutions on a Quantum-Centric Supercomputer <https://arxiv.org/abs/2405.05068>`_,
             arXiv:2405.05068 [quant-ph].
    """
    rng = np.random.default_rng(rand_seed)

    occ_dims = len(np.array(avg_occupancies).shape)
    if occ_dims == 1:
        warnings.warn(
            "Passing avg_occupancies as a 1D array is deprecated. Pass a length-2 tuple containing the spin-up and spin-down occupancies respectively.",
            DeprecationWarning,
            stacklevel=2,
        )
        norb = bitstring_matrix.shape[1] // 2
        avg_occupancies = (np.flip(avg_occupancies[norb:]), np.flip(avg_occupancies[:norb]))

    if num_elec_a < 0 or num_elec_b < 0:
        raise ValueError("The numbers of electrons must be specified as non-negative integers.")

    corrected_dict: defaultdict[str, float] = defaultdict(float)
    occs_array = np.flip(avg_occupancies).flatten()

    bitstring_matrix_corrected = _bipartite_bitstring_correcting_bscast(
        bitstring_matrix,
        occs_array,
        num_elec_a,
        num_elec_b,
        rng=rng,
    )
    for bs_corrected, freq in zip(bitstring_matrix_corrected, probabilities):
        bs_str = "".join("1" if bit else "0" for bit in bs_corrected)
        corrected_dict[bs_str] += freq

    bs_mat_out = np.array([[bit == "1" for bit in bs] for bs in corrected_dict])
    freqs_out = np.array([f for f in corrected_dict.values()])
    freqs_out = np.abs(freqs_out) / np.sum(np.abs(freqs_out))

    return bs_mat_out, freqs_out


def _p_flip_0_to_1(ratio_exp: float, occ: float, eps: float = 0.01) -> float:  # pragma: no cover
    """Calculate the probability of flipping a bit from 0 to 1.

    This function will more aggressively flip bits which are in disagreement
    with the occupation information.

    Args:
        ratio_exp: The ratio of 1's expected in the set of bits
        occ: The occupancy of a particular bit, based estimated ground
            state found at the end of each configuration recovery iteration.
        eps: A value for controlling how aggressively to flip bits

    Returns:
        The probability with which to flip the bit

    """
    # Occupancy is < than naive expectation.
    # Flip 0s to 1 with small (<eps) probability in this case
    if occ < ratio_exp:
        return occ * eps / ratio_exp

    # Occupancy is >= naive expectation.
    # The probability weight to flip the bit increases linearly from ``eps`` to
    # ``1.0`` as the occupation deviates further from the expected ratio
    if ratio_exp == 1.0:
        return 1.0
    slope = (1 - eps) / (1 - ratio_exp)
    intercept = 1 - slope
    return occ * slope + intercept


def _p_flip_0_to_1_bcast(
    ratio_exp: float, occs: np.ndarray, eps: float = 0.01
) -> float:  # pragma: no cover
    """Calculate the probability of flipping a bit from 0 to 1.

    This function will more aggressively flip bits which are in disagreement
    with the occupation information.

    Args:
        ratio_exp: The ratio of 1's expected in the set of bits
        occs: The vector of occupancies for all bits, based estimated ground
            state found at the end of each configuration recovery iteration.
        eps: A value for controlling how aggressively to flip bits

    Returns:
        The probability with which to flip the bit

    """
    if ratio_exp == 1.0:
        return np.ones(len(occs))

    slope = (1 - eps) / (1 - ratio_exp)
    intercept = 1 - slope

    return (occs < ratio_exp) * occs * eps / ratio_exp + (occs >= ratio_exp) * (
        slope * occs + intercept
    )


def _p_flip_1_to_0(ratio_exp: float, occ: float, eps: float = 0.01) -> float:  # pragma: no cover
    """Calculate the probability of flipping a bit from 1 to 0.

    This function will more aggressively flip bits which are in disagreement
    with the occupation information.

    Args:
        ratio_exp: The ratio of 1's expected in the set of bits
        occ: The occupancy of a particular bit, based estimated ground
            state found at the end of each configuration recovery iteration.
        eps: A value for controlling how aggressively to flip bits

    Returns:
        The probability with which to flip the bit

    """
    # Occupancy is < naive expectation.
    # The probability weight to flip the bit decreases linearly from ``1.0`` to
    # ``eps`` as the occupation increases towards the expected ratio
    if occ < ratio_exp:
        slope = -(1.0 - eps) / ratio_exp
        return 1.0 + occ * slope

    # Occupancy is >= naive expectation.
    # Flip 1s to 0 with small (<eps) probability in this case
    if ratio_exp == 0.0:
        return 1 - eps
    slope = -eps / (1 - ratio_exp)
    intercept = eps / (1 - ratio_exp)
    return occ * slope + intercept


def _p_flip_1_to_0_bcast(
    ratio_exp: float, occs: float, eps: float = 0.01
) -> float:  # pragma: no cover
    """Calculate the probability of flipping a bit from 1 to 0.

    This function will more aggressively flip bits which are in disagreement
    with the occupation information.

    Args:
        ratio_exp: The ratio of 1's expected in the set of bits
        occs: The vector of occupancies for all bits, based estimated ground
            state found at the end of each configuration recovery iteration.
        eps: A value for controlling how aggressively to flip bits

    Returns:
        The probability with which to flip the bit

    """
    if ratio_exp == 0.0:
        return np.ones(len(occs))

    return (occs < ratio_exp) * (1.0 + occs * (-(1.0 - eps) / ratio_exp)) + (occs >= ratio_exp) * (
        occs * (-eps / (1 - ratio_exp)) + eps / (1 - ratio_exp)
    )


def _bipartite_bitstring_correcting(
    bit_array: np.ndarray,
    avg_occupancies: np.ndarray,
    hamming_right: int,
    hamming_left: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Use occupancy information and target hamming weight to correct a bitstring.

    Args:
        bit_array: A 1D array of ``bool`` representations of bit values
        avg_occupancies: A 1D array containing the mean occupancy of each orbital.
        hamming_right: The target hamming weight used for the right half of the bitstring
        hamming_left: The target hamming weight used for the left half of the bitstring
        rng: A random number generator

    Returns:
        A corrected bitstring

    """
    # This function must not mutate the input arrays.
    bit_array = bit_array.copy()

    # The number of bits should be even
    num_bits = bit_array.shape[0]
    partition_size = num_bits // 2

    # Get the probability of flipping each bit, separated into LEFT and RIGHT subsystems,
    # based on the avg occupancy of each bit and the target hamming weight
    probs_left = np.zeros(partition_size)
    probs_right = np.zeros(partition_size)
    for i in range(partition_size):
        if bit_array[i]:
            probs_left[i] = _p_flip_1_to_0(hamming_left / partition_size, avg_occupancies[i], 0.01)
        else:
            probs_left[i] = _p_flip_0_to_1(hamming_left / partition_size, avg_occupancies[i], 0.01)

        if bit_array[i + partition_size]:
            probs_right[i] = _p_flip_1_to_0(
                hamming_right / partition_size, avg_occupancies[i + partition_size], 0.01
            )
        else:
            probs_right[i] = _p_flip_0_to_1(
                hamming_right / partition_size, avg_occupancies[i + partition_size], 0.01
            )

    # Normalize
    probs_left = np.absolute(probs_left)
    probs_right = np.absolute(probs_right)
    probs_left = probs_left / np.sum(probs_left)
    probs_right = probs_right / np.sum(probs_right)

    ######################## Handle LEFT bits ########################

    # Get difference between # of 1s and expected # of 1s in LEFT bits
    n_left = np.sum(bit_array[:partition_size])
    n_diff = n_left - hamming_left

    # Too many electrons in LEFT bits
    if n_diff > 0:
        indices_occupied = np.where(bit_array[:partition_size])[0]
        # Get the probabilities that each 1 should be flipped to 0
        p_choice = probs_left[bit_array[:partition_size]] / np.sum(
            probs_left[bit_array[:partition_size]]
        )
        # Correct the hamming by probabilistically flipping some bits to flip to 0
        indices_to_flip = rng.choice(
            indices_occupied, size=round(n_diff), replace=False, p=p_choice
        )
        bit_array[:partition_size][indices_to_flip] = False

    # too few electrons in LEFT bits
    if n_diff < 0:
        indices_empty = np.where(np.logical_not(bit_array[:partition_size]))[0]
        # Get the probabilities that each 0 should be flipped to 1
        p_choice = probs_left[np.logical_not(bit_array[:partition_size])] / np.sum(
            probs_left[np.logical_not(bit_array[:partition_size])]
        )
        # Correct the hamming by probabilistically flipping some bits to flip to 1
        indices_to_flip = rng.choice(
            indices_empty, size=round(np.abs(n_diff)), replace=False, p=p_choice
        )
        bit_array[:partition_size][indices_to_flip] = np.logical_not(
            bit_array[:partition_size][indices_to_flip]
        )

    ######################## Handle RIGHT bits ########################

    # Get difference between # of 1s and expected # of 1s in RIGHT bits
    n_right = np.sum(bit_array[partition_size:])
    n_diff = n_right - hamming_right

    # too many electrons in RIGHT bits
    if n_diff > 0:
        indices_occupied = np.where(bit_array[partition_size:])[0]
        # Get the probabilities that each 1 should be flipped to 0
        p_choice = probs_right[bit_array[partition_size:]] / np.sum(
            probs_right[bit_array[partition_size:]]
        )
        # Correct the hamming by probabilistically flipping some bits to flip to 0
        indices_to_flip = rng.choice(
            indices_occupied, size=round(n_diff), replace=False, p=p_choice
        )
        bit_array[partition_size:][indices_to_flip] = np.logical_not(
            bit_array[partition_size:][indices_to_flip]
        )

    # too few electrons in RIGHT bits
    if n_diff < 0:
        indices_empty = np.where(np.logical_not(bit_array[partition_size:]))[0]
        # Get the probabilities that each 1 should be flipped to 0
        p_choice = probs_right[np.logical_not(bit_array[partition_size:])] / np.sum(
            probs_right[np.logical_not(bit_array[partition_size:])]
        )
        # Correct the hamming by probabilistically flipping some bits to flip to 1
        indices_to_flip = rng.choice(
            indices_empty, size=round(np.abs(n_diff)), replace=False, p=p_choice
        )
        bit_array[partition_size:][indices_to_flip] = np.logical_not(
            bit_array[partition_size:][indices_to_flip]
        )

    return bit_array


def _bipartite_bitstring_correcting_bscast(
    bitstring_matrix: np.ndarray,
    avg_occupancies: np.ndarray,
    hamming_right: int,
    hamming_left: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Use occupancy information and target hamming weight to correct a bitstring.

    Args:
        bitstring_matrix: A 2D array of ``bool`` representations of bit values. Each row is a bitstring
        avg_occupancies: A 1D array containing the mean occupancy of each orbital.
        hamming_right: The target hamming weight used for the right half of the bitstring
        hamming_left: The target hamming weight used for the left half of the bitstring
        rng: A random number generator

    Returns:
        A corrected bitstring

    """
    # This function must not mutate the input arrays.
    bitstring_matrix = bitstring_matrix.copy()

    # The number of bits should be even
    num_bits = bitstring_matrix.shape[1]
    partition_size = num_bits // 2
    bitstring_matrix_left = bitstring_matrix[:, :partition_size]
    bitstring_matrix_right = bitstring_matrix[:, partition_size:]

    P_0_to_1_left = _p_flip_0_to_1_bcast(
        hamming_left / partition_size, avg_occupancies[:partition_size], 0.01
    )
    P_1_to_0_left = _p_flip_1_to_0_bcast(
        hamming_left / partition_size, avg_occupancies[:partition_size], 0.01
    )

    P_0_to_1_right = _p_flip_0_to_1_bcast(
        hamming_right / partition_size, avg_occupancies[partition_size:], 0.01
    )
    P_1_to_0_right = _p_flip_1_to_0_bcast(
        hamming_right / partition_size, avg_occupancies[partition_size:], 0.01
    )

    # Get the probability of flipping each bit, separated into LEFT and RIGHT subsystems,
    # based on the avg occupancy of each bit and the target hamming weight
    probs_left = (1 - bitstring_matrix_left) * P_0_to_1_left + bitstring_matrix_left * P_1_to_0_left
    probs_right = (
        1 - bitstring_matrix_right
    ) * P_0_to_1_right + bitstring_matrix_right * P_1_to_0_right

    # Normalize
    probs_left = np.absolute(probs_left)
    probs_right = np.absolute(probs_right)
    probs_left = probs_left.T
    probs_right = probs_right.T
    probs_left = (probs_left / np.sum(probs_left, axis=0)).T
    probs_right = (probs_right / np.sum(probs_right, axis=0)).T

    ######################## Handle LEFT bits ########################

    # Get difference between # of 1s and expected # of 1s in LEFT bits
    n_left = np.sum(bitstring_matrix_left, axis=1)
    n_diff_left = n_left - hamming_left

    n_right = np.sum(bitstring_matrix_right, axis=1)
    n_diff_right = n_right - hamming_right

    for i in range(bitstring_matrix.shape[0]):
        # Too many electrons in LEFT bits
        if n_diff_left[i] > 0:
            indices_occupied = np.where(bitstring_matrix_left[i])[0]
            # Get the probabilities that each 1 should be flipped to 0
            p_choice = probs_left[i, bitstring_matrix_left[i]] / np.sum(
                probs_left[i, bitstring_matrix_left[i]]
            )
            # Correct the hamming by probabilistically flipping some bits to flip to 0
            indices_to_flip = rng.choice(
                indices_occupied, size=round(n_diff_left[i]), replace=False, p=p_choice
            )
            bitstring_matrix[i, :partition_size][indices_to_flip] = False

        # too few electrons in LEFT bits
        if n_diff_left[i] < 0:
            indices_empty = np.where(np.logical_not(bitstring_matrix_left[i]))[0]
            # Get the probabilities that each 0 should be flipped to 1
            p_choice = probs_left[i, np.logical_not(bitstring_matrix_left[i])] / np.sum(
                probs_left[i, np.logical_not(bitstring_matrix_left[i])]
            )
            # Correct the hamming by probabilistically flipping some bits to flip to 1
            indices_to_flip = rng.choice(
                indices_empty, size=round(np.abs(n_diff_left[i])), replace=False, p=p_choice
            )
            bitstring_matrix[i, :partition_size][indices_to_flip] = np.logical_not(
                bitstring_matrix_left[i][indices_to_flip]
            )

        ######################## Handle RIGHT bits ########################

        # Get difference between # of 1s and expected # of 1s in RIGHT bits

        # too many electrons in RIGHT bits
        if n_diff_right[i] > 0:
            indices_occupied = np.where(bitstring_matrix_right[i])[0]
            # Get the probabilities that each 1 should be flipped to 0
            p_choice = probs_right[i, bitstring_matrix_right[i]] / np.sum(
                probs_right[i, bitstring_matrix_right[i]]
            )
            # Correct the hamming by probabilistically flipping some bits to flip to 0
            indices_to_flip = rng.choice(
                indices_occupied, size=round(n_diff_right[i]), replace=False, p=p_choice
            )
            bitstring_matrix[i, partition_size:][indices_to_flip] = np.logical_not(
                bitstring_matrix_right[i][indices_to_flip]
            )

        # too few electrons in RIGHT bits
        if n_diff_right[i] < 0:
            indices_empty = np.where(np.logical_not(bitstring_matrix_right[i]))[0]
            # Get the probabilities that each 1 should be flipped to 0
            p_choice = probs_right[i, np.logical_not(bitstring_matrix_right[i])] / np.sum(
                probs_right[i, np.logical_not(bitstring_matrix_right[i])]
            )
            # Correct the hamming by probabilistically flipping some bits to flip to 1
            indices_to_flip = rng.choice(
                indices_empty, size=round(np.abs(n_diff_right[i])), replace=False, p=p_choice
            )
            bitstring_matrix[i, partition_size:][indices_to_flip] = np.logical_not(
                bitstring_matrix_right[i][indices_to_flip]
            )

    return bitstring_matrix

###########################################################################################################

"""
run_sqd_dice_all.py  –  Dice + per-iteration checkpoint + full final save
"""
import argparse, os, re, pickle, time, socket
from pathlib import Path

import ray
from ray.util.placement_group import placement_group
import random
from collections import defaultdict

import time as _t
t0 = _t.perf_counter()
def tic(n_orb, msg: str):
    now = _t.perf_counter()
    print(f"[{n_orb}o] {msg:40s}  +{now - tic.last:8.3f}s  (total {now - t0:8.3f}s)",
          flush=True)
    tic.last = now
tic.last = t0

import numpy as np
from typing import Sequence

# ╭─ USER SETTINGS ────────────────────────────────────────────────╮
BATCH_CPUS          = 8
NUM_BATCHES         = 4
ITERATIONS          = 10
SAMPLES_PER_BATCH   = 1_000
MIN_DELAY_JOBS      = 5
MAX_DELAY_JOBS      = 10
MIN_DELAY_BATCH     = 5
MAX_DELAY_BATCH     = 10
N_SHOTS_FROM_JOB    = 60          # how many “shots” objects to merge per job. Multiply per 100k

SCRATCH       = Path("/home/mabarroca/lithium_surface_reactions/Hams")
RESULT_BASE   = Path("/media/storage/mabarroca/SQD_files/full/SQD_runs")
TMP_DIR       = Path("/media/storage/mabarroca/tmp")
PYSCF_TMP     = TMP_DIR / "pyscf"

#               ↓↓↓  HARD-CODED HW JOB IDS  ↓↓↓
HW_JOB_IDS_old = {
    2:"d0d4ywkqnmvg0087ray0",
    4:"d0d4yzb6rr3g0087yc10",
    6:"d0d4z2cd8drg008zc740",
    8:"d0d4z6wqnmvg0087rb00",
    10:"d0d4zddd8drg008zc750",
    12: "d0d4zp6rxz8g008aw2fg",
    14: "d0d50asrxz8g008aw2m0",
    16: "d0d50naqnmvg0087rb9g",
    17: "czzqcrkrxz8g008fd5dg",
    20: "czzqd6wd8drg008j47c0",
    23: "d00066r6rr3g008mrtqg",
    25: "d00073m6rr3g008mrtsg",
    27: "d0d536c6rr3g0087yd30",
    30: "d00090wqnmvg008wckh0",
    32: "d0d54nad8drg008zc8q0",
    34: "d0d55gprxz8g008aw45g",
    36: "d0d56bsqnmvg0087rcqg",
    38:"d0d5795qnmvg0087rd30",
    40:"d0d587rkzhn0008w0fc0",
}

HW_JOB_IDS = {
    2:"d1ep8esefiqc73c0g9c0",
    4:"d1ep8g9bdals73bopb90",
    6:"d1ep8i9bdals73bopbb0",
    8:"d1ep8l9bdals73bopbe0",
    10:"d1ep8p4efiqc73c0g9lg",
    12: "d1ep8tpbdals73bopbm0",
    14: "d1ep9acqj0lc739l3teg",
    16: "d1epcbsqj0lc739l409g",
    17: "d1epeaot4q0s739mpp5g",
    20: "d1epek9bdals73bopgt0",
    23: "d1epiccefiqc73c0gilg",
    25: "d1epiq4efiqc73c0gj3g",
    27: "d1epj8kqj0lc739l46rg",
    30: "d1epjl8t4q0s739mpuag",
    32: "d1epnr4efiqc73c0gnr0",
    34: "d1jduhr9fb3c73ef1sj0", #"d1j1sfed6jhs73fbgo8g", #d1jduhr9fb3c73ef1sj0
    36: "d1jdv4n29o4s73an4md0", #"d1j1t5h0phoc73bu6kng", #d1jdv4n29o4s73an4md0
    38: "d1jdvocuvp6s73c7hpn0", #"d1j1tsh0phoc73bu6lcg", #d1jdvocuvp6s73c7hpn0
    40: "d1je0ej9fb3c73ef1urg", #"d1j1uleg8sfs73ffa4j0", #d1je0ej9fb3c73ef1urg
}

_ibm_service = None
def _get_ibm_service():
    global _ibm_service
    if _ibm_service is None:
        from qiskit_ibm_runtime import QiskitRuntimeService
        _ibm_service = QiskitRuntimeService(token="",
            channel="ibm_cloud",
            instance="qcsc-premium-us"
            )
    return _ibm_service

# ─────────────────────────────────────────────────────────────────
# ╭──────────────────────── helper ────────────────────────────────╮
def discover_orbitals():
    return sorted(HW_JOB_IDS.keys())
# ╰────────────────────────────────────────────────────────────────╯

# ── Dice‐batch solver (8 CPUs) ────────────────────────────────────
@ray.remote(num_cpus=BATCH_CPUS)
def process_batch_ray(batch, hcore, eri, nuc_e):
    time.sleep(random.uniform(2, 5)) 
    import numpy as np, os, socket
    from qiskit_addon_sqd.fermion import bitstring_matrix_to_ci_strs
    from qiskit_addon_dice_solver import solve_fermion

    os.environ["TMPDIR"] = str(TMP_DIR)
    print(batch.shape)
    addrs = bitstring_matrix_to_ci_strs(batch, open_shell=False)
    print(f"[{socket.gethostname()}] batch dim={len(addrs[0])*len(addrs[1])}", flush=True)

    energy, state, occs = solve_fermion(
        batch, hcore, eri,
        mpirun_options=["-n", str(BATCH_CPUS)],
        temp_dir=str(TMP_DIR),
    )
    energy += nuc_e
    occ_vec = np.append(occs[0], occs[1])
    return energy, occ_vec, state.amplitudes, (state.ci_strs_a, state.ci_strs_b)

# ── Orbital driver (0 CPU) with per-iteration checkpoint ──────────
@ray.remote(num_cpus=0)
def run_sqd_for_orbital(n_orb: int, pg: placement_group):
    """Everything identical to the previous script except §2 (counts load)."""
    import numpy as np, hickle, os, h5py, re, sys
    from pyscf import gto, scf
    from qiskit_nature.second_q.operators.tensor_ordering import to_physicist_ordering
    from qiskit_addon_sqd.counts import counts_to_arrays
    from qiskit_addon_sqd.configuration_recovery import recover_configurations
    from qiskit_addon_sqd.subsampling import postselect_and_subsample
    from qiskit_addon_sqd.fermion import flip_orbital_occupancies

    # temp dirs etc.
    os.environ.update(
        TMPDIR=str(TMP_DIR),
        TEMP=str(TMP_DIR),
        TMP=str(TMP_DIR),
        PYSCF_TMPDIR=str(PYSCF_TMP),
        JAX_PLATFORMS="cpu",
    )

    # 1) Build Hamiltonian
    hf = SCRATCH / f"Li_full/gth-dzv_dft_k0_HFtrans_7_NO_{n_orb}.h5"
    if not hf.exists():
        return f"{n_orb}o SKIPPED (no integrals)"
    ints = hickle.load(hf)
    n     = ints['no']
    na,nb = ints['na'],ints['nb']

    mol               = gto.M(verbose=2)
    mol.nelectron     = na+nb
    mol.spin          = na-nb
    mol.norb          = n
    mol.incore_anyway = True
    mol.nao_nr        = lambda *args : n
    mol.energy_nuc    = lambda *args : ints['h0']

    if(na==nb):
        mf            = scf.RHF(mol)
        mf.get_hcore  = lambda *args: ints['h1'][0,:,:]
        mf.get_ovlp   = lambda *args: np.eye(n)
        mf._eri       = np.einsum('gpr,gqs->prqs',ints['h2'][0][0],ints['h2'][0][0])
        rho           = np.zeros((n,n))
        for i in range(na): rho[i,i] += 1.0
        for i in range(nb): rho[i,i] += 1.0
    else:
        mf            = scf.ROHF(mol)
        mf.get_hcore  = lambda *args: ints['h1'][0,:,:]
        mf.get_ovlp   = lambda *args: np.eye(n)
        mf._eri       = np.einsum('gpr,gqs->prqs',ints['h2'][0][0],ints['h2'][0][0])
        rho           = np.zeros((2,n,n))
        for i in range(na): rho[0,i,i] += 1.0
        for i in range(nb): rho[1,i,i] += 1.0
    E0 = mf.kernel(rho)
    if(not mf.converged):
        mf = scf.newton(mf)
        E0 = mf.kernel(mf.make_rdm1())

    if mf.mol.symmetry:
        idx = symm.label_orb_symm(
            mf.mol, mf.mol.irrep_id, mf.mol.symm_orb, mf.mo_coeff
        )
        orbsym = [IRREP_ID_MOLPRO[mf.mol.groupname][i] for i in idx]

    hcore = mf.get_hcore()
    eri = mf._eri
    nuc_e = mf.mol.energy_nuc()
    
    print("Ham built.")
    tic(n_orb,"Hamiltonian built")

    # ② Counts from hardware ---------------------------------------------------
    job_id = HW_JOB_IDS.get(n_orb)
    if job_id is None:
        return f"{n_orb}o SKIPPED (no job-id)"
    print(f"{n_orb}o: downloading counts from job {job_id}", flush=True)

    service = _get_ibm_service()
    try:
        job = service.job(job_id)
        job_result = job.result()   # cached by Qiskit once per worker
    except Exception as err:
        return f"{n_orb}o SKIPPED (job fetch failed: {err})"

    merged = defaultdict(int)
    for i in range(min(N_SHOTS_FROM_JOB, len(job_result))):
        merged_dict = job_result[i].data.c.get_counts()
        for k,v in merged_dict.items():
            merged[k] += v
    counts_dict = dict(merged)
    
    counts_pkl = RESULT_BASE / f"{n_orb}o/hw_counts.pkl"
    counts_pkl.parent.mkdir(parents=True, exist_ok=True)
    
    if not counts_pkl.exists():
        try:
            with counts_pkl.open("wb") as fh:
                pickle.dump(counts_dict, fh)
            print(f"{n_orb}o: hardware counts cached → {counts_pkl}", flush=True)
        except Exception as err:
            print(f"{n_orb}o: WARNING – couldn’t cache counts ({err})", flush=True)

    bs_full, pr_full = counts_to_arrays(counts_dict)
    
    print("Counts loaded.")
    tic(n_orb, "counts fetched & converted")

    # 3) Setup placement group for 4 batches × 8 CPUs
    #pg = placement_group([{"CPU": BATCH_CPUS}] * NUM_BATCHES, strategy="PACK")
    #ray.get(pg.ready())

    # 4) Checkpoint file
    ckpt_file = RESULT_BASE / f"{n_orb}o/iteration_ckpt_hw_7.h5"
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    # 5) Allocate per-iteration storage
    e_hist = np.zeros((ITERATIONS, NUM_BATCHES))
    #s_hist = np.zeros((ITERATIONS, NUM_BATCHES))
    occ_hist = np.zeros((ITERATIONS, 2 * n))
    ci_hist = [[None] * NUM_BATCHES for _ in range(ITERATIONS)]
    addr_hist = [[None] * NUM_BATCHES for _ in range(ITERATIONS)]
    occupancies = None
    rand_seed = 469420

    # Resume which iteration to start
    start_it = 0
    if ckpt_file.exists():
        with h5py.File(ckpt_file, "r") as f:
            for it in range(ITERATIONS):
                done = [
                    k
                    for k in f.keys()
                    if k.startswith(f"e_hist_{it}_batch_")
                ]
                if len(done) == NUM_BATCHES:
                    start_it += 1
                else:
                    break
    print(f"{n_orb}o: resuming from iteration {start_it}", flush=True)

    # Reload occupancies from the last completed iteration to resume properly
    if start_it > 0:
        print(f"[{n_orb}o] Reloading occupancies from completed iteration {start_it - 1}...", flush=True)
        with h5py.File(ckpt_file, "r") as f:
            occ_sum = np.zeros(2 * n)
            completed_batches = 0
            for b in range(NUM_BATCHES):
                key = f"occ_hist_{start_it - 1}_batch_{b}"
                if key in f:
                    occ_sum += f[key][()]
                    completed_batches += 1
            if completed_batches > 0:
                avg_occ = occ_sum / completed_batches
                occupancies = flip_orbital_occupancies(avg_occ)
                print(f"[{n_orb}o] Occupancies reloaded.", flush=True)
            else:
                print(f"[{n_orb}o] WARNING: Could not find occupancy data for iteration {start_it - 1} to resume.", flush=True)
            key_pattern = re.compile(r"^(.*?)_(\d+)_batch_(\d+)$")
            # First, parse all data into a structured dict
            parsed_data = defaultdict(lambda: defaultdict(dict))
            for key, value in f.items():
                match = key_pattern.match(key)
                if match:
                    dtype, it_str, b_str = match.groups()
                    it, b = int(it_str), int(b_str)
                    parsed_data[it][b][dtype] = value[()]
            tic(n_orb, f"Data parsed") 

            # Second, populate the main history arrays from the parsed data
            for it in range(ITERATIONS):
                occ_sum_for_iter = np.zeros(2 * n)
                successful_batches = 0
                for b in range(NUM_BATCHES):
                    batch_data = parsed_data.get(it, {}).get(b, {})
                    if 'e_hist' in batch_data:
                        e_hist[it, b] = batch_data['e_hist']
                    if 'occ_hist' in batch_data:
                        occ_sum_for_iter += batch_data['occ_hist']
                        successful_batches += 1
                    # if 'ci_coeffs' in batch_data:
                    #     ci_hist[it][b] = batch_data['ci_coeffs']
                    # if 'addresses_alpha' in batch_data and 'addresses_beta' in batch_data:
                    #     addr_hist[it][b] = (batch_data['addresses_alpha'], batch_data['addresses_beta'])
                
                if successful_batches > 0:
                    occ_hist[it] = occ_sum_for_iter / successful_batches
            tic(n_orb, f"Data populated")    
            
    if start_it >= ITERATIONS:
        print(f"[{n_orb}o] All iterations complete. Reconstructing final file from checkpoint...", flush=True)
        with h5py.File(ckpt_file, "r") as f:
            key_pattern = re.compile(r"^(.*?)_(\d+)_batch_(\d+)$")
            # First, parse all data into a structured dict
            parsed_data = defaultdict(lambda: defaultdict(dict))
            for key, value in f.items():
                match = key_pattern.match(key)
                if match:
                    dtype, it_str, b_str = match.groups()
                    it, b = int(it_str), int(b_str)
                    parsed_data[it][b][dtype] = value[()]

            # Second, populate the main history arrays from the parsed data
            for it in range(ITERATIONS):
                occ_sum_for_iter = np.zeros(2 * n)
                successful_batches = 0
                for b in range(NUM_BATCHES):
                    batch_data = parsed_data.get(it, {}).get(b, {})
                    if 'e_hist' in batch_data:
                        e_hist[it, b] = batch_data['e_hist']
                    if 'occ_hist' in batch_data:
                        occ_sum_for_iter += batch_data['occ_hist']
                        successful_batches += 1
                    if 'ci_coeffs' in batch_data:
                        ci_hist[it][b] = batch_data['ci_coeffs']
                    if 'addresses_alpha' in batch_data and 'addresses_beta' in batch_data:
                        addr_hist[it][b] = (batch_data['addresses_alpha'], batch_data['addresses_beta'])
                
                if successful_batches > 0:
                    occ_hist[it] = occ_sum_for_iter / successful_batches
                    
    # 6) Main SQD loop
    for it in range(start_it, ITERATIONS):
        if occupancies is None:
            bs, pr = bs_full, pr_full
        else:
            #bs, pr = recover_configurations(
            #     bs_full, pr_full, occupancies, na, nb, rand_seed
            # )
            bs, pr = recover_configurations_bcast(
                bs_full, pr_full, occupancies, na, nb, rand_seed
            )
            # bs, pr = recover_fast(bs_full, pr_full,
            #         na, nb, seed=rand_seed)
        tic(n_orb, f"Configs recovered") 
        t0 = time.time()
        batches = postselect_and_subsample(
            bs,
            pr,
            hamming_right=na,
            hamming_left=nb,
            samples_per_batch=SAMPLES_PER_BATCH,
            num_batches=NUM_BATCHES,
            rand_seed=rand_seed,
        )
        print(f"[{n_orb}o] subsampling done in {time.time()-t0:.1f}s")
        tic(n_orb, f"iteration {it} – batches created") 

        # dispatch all NUM_BATCHES in parallel, staggered
        print(f"{n_orb}o: Starting iteration {it}")
        refs = []
        for b in range(NUM_BATCHES):
            print(f"{n_orb}o: submit batch {b}", flush=True)
            r = process_batch_ray.options(
                placement_group=pg,
                placement_group_bundle_index=-1,
            ).remote(batches[b], hcore, eri, nuc_e)
            refs.append((b, r))
            time.sleep(random.uniform(MIN_DELAY_BATCH, MAX_DELAY_BATCH))

                # collect results
        successful_batches = 0
        for b, r in refs:
            try:
                e, oc, ci, addr = ray.get(r)
                e_hist[it, b] = e
                occ_hist[it] += oc # Sum up occupancies from successful batches
                ci_hist[it][b] = ci
                addr_hist[it][b] = addr
                successful_batches += 1
            except Exception as e_batch:
                print(f"!!! WARNING: Orbital {n_orb}, iteration {it}, batch {b} FAILED.", flush=True)
                print(f"    Error: {e_batch}", flush=True)
                # Mark failed batch data, e.g., with a NaN (Not a Number)
                e_hist[it, b] = np.nan 
        print(f"Energies from batches: {e_hist}")
        tic(n_orb, f"iteration {it} – all ray.get done")

        print(f"{n_orb}o: Finished iteration {it} with {successful_batches}/{NUM_BATCHES} successful batches.")

        # Normalize the occupancy history only by the number of successful batches
        if successful_batches > 0:
            occ_hist[it] /= successful_batches

        # checkpoint this iteration (all batches)
        with h5py.File(ckpt_file, "a") as f:
            for b in range(NUM_BATCHES):
                if f.get(f"e_hist_{it}_batch_{b}") is None:
                    f.create_dataset(f"e_hist_{it}_batch_{b}", data=e_hist[it, b])
                    #f.create_dataset(f"s_hist_{it}_batch_{b}", data=s_hist[it, b])
                    f.create_dataset(f"occ_hist_{it}_batch_{b}", data=occ_hist[it, b])
                    # f.create_dataset(
                    #     f"ci_coeffs_{it}_batch_{b}", data=ci_hist[it][b]
                    # )
                    # f.create_dataset(
                    #     f"addresses_alpha_{it}_batch_{b}", data=addr_hist[it][b][0]
                    # )
                    # f.create_dataset(
                    #     f"addresses_beta_{it}_batch_{b}", data=addr_hist[it][b][1]
                    # )
        print(f"{n_orb}o: Checkpointed iteration {it}")
        tic(n_orb, f"iteration {it} – checkpoint written")

        occupancies = flip_orbital_occupancies(occ_hist[it])

    # 7) Final results file
    final_file = RESULT_BASE / f"{n_orb}o/hw_aachen_dice_7.h5"
    with h5py.File(final_file, "w") as f:
        f.create_dataset("e_hist", data=e_hist)
        #f.create_dataset("s_hist", data=s_hist)
        f.create_dataset("occ_hist", data=occ_hist)
        grp = f.create_group("final_iteration_data")
        last_it = ITERATIONS - 1
        for b in range(NUM_BATCHES):
            if ci_hist[last_it][b] is not None:
                grp.create_dataset(f"ci_coeffs_batch_{b}", data=ci_hist[last_it][b])
                grp.create_dataset(
                    f"addresses_alpha_batch_{b}", data=addr_hist[last_it][b][0]
                )
                grp.create_dataset(
                    f"addresses_beta_batch_{b}", data=addr_hist[last_it][b][1]
                )
    print(f"{n_orb}o: Finished!")

    return f"{n_orb}o ✓"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orbs", nargs="+", type=int)
    args = parser.parse_args()
    orbs = args.orbs or discover_orbitals()
    print("Orbitals to process:", orbs, flush=True)

    ray.init(
        address="auto",
        runtime_env={
            "env_vars": {
                "TMPDIR": str(TMP_DIR),
                "TEMP": str(TMP_DIR),
                "TMP": str(TMP_DIR),
                "PYSCF_TMPDIR": str(PYSCF_TMP),
                "JAX_PLATFORMS": "cpu",
            }
        },
    )

    num_available_nodes = len([n for n in ray.nodes() if n["Alive"]])
    # The number of orbitals to run in parallel.
    # For example, if you have 3 nodes, this will be 3.
    num_concurrent_orbitals = min(len(orbs), num_available_nodes)
    print(f"Will run up to {num_concurrent_orbitals} orbitals concurrently.")

    orbital_bundle = {"CPU": BATCH_CPUS * NUM_BATCHES}
    pg = placement_group([orbital_bundle] * num_concurrent_orbitals, strategy="SPREAD")
    print("Waiting for nodes to be reserved...")
    ray.get(pg.ready())
    print(f"Successfully reserved {num_concurrent_orbitals} nodes.")

    # --- NEW JOB SUBMISSION LOGIC ---

    # Create an iterator for the orbitals so we can pull from it.
    orbital_iterator = iter(orbs)
    
    # Lists to keep track of running jobs and their results
    running_futures = []
    results = []

    # Start the initial batch of concurrent jobs
    for i in range(num_concurrent_orbitals):
        try:
            orb_num = next(orbital_iterator)
            print(f"Submitting initial job for orbital {orb_num}")
            ref = run_sqd_for_orbital.options(
                name=f"sqd_{orb_num}o",
                placement_group=pg,
                placement_group_bundle_index=i
            ).remote(orb_num, pg)
            running_futures.append(ref)
            
            if i < num_concurrent_orbitals - 1: # Don't sleep after the last one
                 time.sleep(random.uniform(MIN_DELAY_JOBS, MAX_DELAY_JOBS))
        except StopIteration:
            # Fewer orbitals than available slots
            break
            
    print(f"\n{len(running_futures)} initial jobs submitted. Starting main loop...")

    # Main loop: wait for a job to finish, then start a new one
    while running_futures:
        # 1. Wait for ANY of the running jobs to complete
        finished_futures, running_futures = ray.wait(running_futures, num_returns=1)
        
        # 2. Get the result of the finished job, now safely
        try:
            result = ray.get(finished_futures[0])
            print(f"COMPLETED: {result}", flush=True)
            results.append(result)
        except Exception as e_orbital:
            print(f"!!! ERROR: An entire orbital job has FAILED and will not be retried.", flush=True)
            print(f"    Error details: {e_orbital}", flush=True)

        # 3. Try to submit the NEXT job from the list
        try:
            next_orb_num = next(orbital_iterator)
            
            #print(f"Job finished. Waiting for {DELAY_BETWEEN_JOBS}s before submitting the next one...", flush=True)
            time.sleep(random.uniform(MIN_DELAY_JOBS, MAX_DELAY_JOBS))
            
            print(f"Submitting new job for orbital {next_orb_num}", flush=True)
            # Find which bundle index is now free. This is more complex than needed.
            # A simpler approach is to just let Ray handle placement within the PG.
            # However, for explicit control, we can find the finished bundle.
            # For simplicity here, we'll let Ray pick any available bundle in the PG.
            ref = run_sqd_for_orbital.options(
                name=f"sqd_{next_orb_num}o",
                placement_group=pg,
            ).remote(next_orb_num, pg)
            running_futures.append(ref)
        except StopIteration:
            # No more orbitals to run, the pool will shrink.
            print("No more orbitals to submit. Waiting for remaining jobs to finish...")
            
    print("\nAll orbitals processed.")
    print("Final results:", results)

    ray.util.remove_placement_group(pg)
    ray.shutdown()


if __name__ == "__main__":
    main()