from __future__ import annotations

import logging
from typing import Literal

import numpy as np
from torch import Tensor

logger = logging.getLogger(__name__)

def quantize_embeddings(
    embeddings: Tensor | np.ndarray,
    precision: Literal["float32", "int8", "uint8", "binary", "ubinary"],
    ranges: np.ndarray | None = None,
    calibration_embeddings: np.ndarray | None = None,
) -> np.ndarray:
    """
    Quantizes embeddings to a lower precision. This can be used to reduce the memory footprint and increase the
    speed of similarity search. The supported precisions are "float32", "int8", "uint8", "binary", and "ubinary".

    Args:
        embeddings: Unquantized (e.g. float) embeddings with to quantize
            to a given precision
        precision: The precision to convert to. Options are "float32",
            "int8", "uint8", "binary", "ubinary".
        ranges (Optional[np.ndarray]): Ranges for quantization of
            embeddings. This is only used for int8 quantization, where
            the ranges refers to the minimum and maximum values for each
            dimension. So, it's a 2D array with shape (2,
            embedding_dim). Default is None, which means that the ranges
            will be calculated from the calibration embeddings.
        calibration_embeddings (Optional[np.ndarray]): Embeddings used
            for calibration during quantization. This is only used for
            int8 quantization, where the calibration embeddings can be
            used to compute ranges, i.e. the minimum and maximum values
            for each dimension. Default is None, which means that the
            ranges will be calculated from the query embeddings. This is
            not recommended.

    Returns:
        Quantized embeddings with the specified precision
    """
    if isinstance(embeddings, Tensor):
        embeddings = embeddings.cpu().numpy()
    elif isinstance(embeddings, list):
        if isinstance(embeddings[0], Tensor):
            embeddings = [embedding.cpu().numpy() for embedding in embeddings]
        embeddings = np.array(embeddings)
    if embeddings.dtype in (np.uint8, np.int8):
        raise Exception("Embeddings to quantize must be float rather than int8 or uint8.")

    if precision == "float32":
        return embeddings.astype(np.float32)

    if precision.endswith("int8"):
        # Either use the 1. provided ranges, 2. the calibration dataset or 3. the provided embeddings
        if ranges is None:
            if calibration_embeddings is not None:
                ranges = np.vstack((np.min(calibration_embeddings, axis=0), np.max(calibration_embeddings, axis=0)))
            else:
                if embeddings.shape[0] < 100:
                    logger.warning(
                        f"Computing {precision} quantization buckets based on {len(embeddings)} embedding{'s' if len(embeddings) != 1 else ''}."
                        f" {precision} quantization is more stable with `ranges` calculated from more embeddings "
                        "or a `calibration_embeddings` that can be used to calculate the buckets."
                    )
                ranges = np.vstack((np.min(embeddings, axis=0), np.max(embeddings, axis=0)))
        starts = ranges[0, :]
        steps = (ranges[1, :] - ranges[0, :]) / 255

        if precision == "uint8":
            return ((embeddings - starts) / steps).astype(np.uint8)
        elif precision == "int8":
            return ((embeddings - starts) / steps - 128).astype(np.int8)

    if precision == "binary":
        return (np.packbits(embeddings > 0).reshape(embeddings.shape[0], -1) - 128).astype(np.int8)

    if precision == "ubinary":
        return np.packbits(embeddings > 0).reshape(embeddings.shape[0], -1)

    raise ValueError(f"Precision {precision!r} is not supported")


def dequantize_embeddings(
    quantized_embeddings: Tensor | np.ndarray,
    precision: Literal["int8", "uint8"],
    ranges: np.ndarray,
) -> np.ndarray:
    """
    Reconstruct float32 embeddings from quantized representations using fixed ranges.

    Args:
        quantized_embeddings: Embeddings quantized to int8/uint8.
        precision: Quantized precision, either "int8" or "uint8".
        ranges: Array of shape (2, embedding_dim) with [min, max] per dimension
            used during quantization.

    Returns:
        Reconstructed embeddings as float32 ndarray.
    """
    if isinstance(quantized_embeddings, Tensor):
        quantized_np = quantized_embeddings.cpu().numpy()
    else:
        quantized_np = np.asarray(quantized_embeddings)

    if ranges is None or ranges.shape[0] != 2:
        raise ValueError("ranges must be provided with shape (2, embedding_dim)")

    starts = ranges[0, :].astype(np.float32)
    denom = (ranges[1, :] - ranges[0, :]).astype(np.float32)
    steps = np.where(denom == 0.0, 1.0, denom / 255.0)

    if precision == "uint8":
        values = quantized_np.astype(np.float32)
    elif precision == "int8":
        values = quantized_np.astype(np.float32) + 128.0
    else:
        raise ValueError(f"Unsupported precision {precision!r} for dequantization")

    return values * steps + starts


def evaluate_quantization_l1(
    original_embeddings: Tensor | np.ndarray,
    quantized_embeddings: Tensor | np.ndarray,
    precision: Literal["int8", "uint8"],
    ranges: np.ndarray,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> np.ndarray | float:
    """
    Evaluate L1 distance between original embeddings and their dequantized counterparts.

    Args:
        original_embeddings: Original float embeddings (Tensor or ndarray).
        quantized_embeddings: Quantized embeddings (Tensor or ndarray).
        precision: Quantization precision of quantized_embeddings ("int8" or "uint8").
        ranges: Ranges used for quantization with shape (2, embedding_dim).
        reduction: Aggregation over batch dimension: "mean", "sum", or "none".

    Returns:
        If reduction is "none", returns per-sample L1 distances as ndarray.
        Otherwise returns a scalar float.
    """
    if isinstance(original_embeddings, Tensor):
        original_np = original_embeddings.detach().cpu().numpy().astype(np.float32)
    else:
        original_np = np.asarray(original_embeddings, dtype=np.float32)

    reconstructed = dequantize_embeddings(quantized_embeddings, precision, ranges).astype(np.float32)

    if original_np.shape != reconstructed.shape:
        raise ValueError(
            f"Shape mismatch: original {original_np.shape} vs reconstructed {reconstructed.shape}"
        )

    per_sample_l1 = np.sum(np.abs(original_np - reconstructed), axis=-1)

    if reduction == "none":
        return per_sample_l1
    if reduction == "mean":
        return float(np.mean(per_sample_l1))
    if reduction == "sum":
        return float(np.sum(per_sample_l1))

    raise ValueError(f"Unsupported reduction {reduction!r}")