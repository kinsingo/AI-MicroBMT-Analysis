"""ONNX ReferenceEvaluator compatibility for the supplied inference models.

ONNX 1.18's Python Resize implementation indexes an optional zero-length ROI.
The source models use nearest/asymmetric/floor with empty ROI. This implements
that coordinate rule with NumPy indexing, without changing the model graph.
GatherElements avoids np.choose's choice limit; inference BatchNormalization
uses saved statistics even when the irrelevant training momentum is explicit.
"""
from __future__ import annotations

import numpy as np
from onnx.reference import ReferenceEvaluator
from onnx.reference.ops.op_resize import Resize as _UpstreamResize
from onnx.reference.op_run import OpRun


class Resize(_UpstreamResize):
    def _run(self, X, roi=None, scales=None, sizes=None, antialias=None,
             axes=None, coordinate_transformation_mode=None, cubic_coeff_a=None,
             exclude_outside=None, extrapolation_value=None,
             keep_aspect_ratio_policy=None, mode=None, nearest_mode=None):
        roi = None if roi is None or np.asarray(roi).size == 0 else roi
        scales = None if scales is None or np.asarray(scales).size == 0 else scales
        sizes = None if sizes is None or np.asarray(sizes).size == 0 else sizes
        if (mode == "nearest" and coordinate_transformation_mode == "asymmetric"
                and nearest_mode == "floor" and not antialias
                and keep_aspect_ratio_policy in (None, "stretch") and roi is None):
            dimensions = list(range(X.ndim)) if axes is None else list(axes)
            if sizes is not None:
                output_sizes = np.asarray(sizes, dtype=np.int64)
                factors = output_sizes / np.array([X.shape[axis] for axis in dimensions], dtype=np.float64)
            elif scales is not None:
                factors = np.asarray(scales, dtype=np.float64)
                output_sizes = np.floor(np.array([X.shape[axis] for axis in dimensions]) * factors).astype(np.int64)
            else:
                raise ValueError("Resize requires either scales or sizes")
            if len(dimensions) != len(factors) or np.any(factors <= 0) or np.any(output_sizes <= 0):
                raise ValueError("Invalid Resize scales/sizes")
            result = X
            for axis, length, scale in zip(dimensions, output_sizes, factors):
                if length == X.shape[axis] and scale == 1:
                    continue
                indices = np.floor(np.arange(length, dtype=np.float64) / scale).astype(np.int64)
                result = np.take(result, np.clip(indices, 0, X.shape[axis] - 1), axis=axis)
            return (result,)
        return super()._run(X, roi, scales, sizes, antialias, axes,
            coordinate_transformation_mode, cubic_coeff_a, exclude_outside,
            extrapolation_value, keep_aspect_ratio_policy, mode, nearest_mode)


class GatherElements(OpRun):
    """Exact indexed gather without np.choose's limit of 64 choices."""
    op_domain = ""

    def _run(self, data, indices, axis=0):
        axis = axis % data.ndim
        if data.ndim != indices.ndim:
            raise ValueError("GatherElements data/indices must have the same rank")
        if indices.dtype.kind not in "iu":
            raise ValueError("GatherElements indices must be integers")
        if np.any(indices < -data.shape[axis]) or np.any(indices >= data.shape[axis]):
            raise IndexError("GatherElements index outside axis bounds")
        for number, length in enumerate(indices.shape):
            if number != axis and length > data.shape[number]:
                raise ValueError("GatherElements non-axis index dimension exceeds data")
        slices = tuple(slice(None) if number == axis else slice(0, length)
                       for number, length in enumerate(indices.shape))
        return (np.take_along_axis(data[slices], indices, axis=axis),)


class BatchNormalization(OpRun):
    """ONNX inference mode: one output, saved mean/variance, no momentum update."""
    op_domain = ""

    def _run(self, x, scale, bias, mean, variance, epsilon=None, momentum=None,
             training_mode=None):
        if len(self.onnx_node.output) != 1 or training_mode:
            raise NotImplementedError("Reference compatibility supports inference BatchNormalization only")
        if x.ndim < 2:
            raise ValueError("BatchNormalization expects an N,C,... input")
        shape = (1, -1) + (1,) * (x.ndim - 2)
        epsilon = np.asarray(1e-5 if epsilon is None else epsilon, dtype=x.dtype)
        output = ((x - mean.reshape(shape)) / np.sqrt(variance.reshape(shape) + epsilon)
                  * scale.reshape(shape) + bias.reshape(shape))
        return (output.astype(x.dtype, copy=False),)


def make_reference_evaluator(model) -> ReferenceEvaluator:
    return ReferenceEvaluator(model, new_ops=[Resize, GatherElements, BatchNormalization])
