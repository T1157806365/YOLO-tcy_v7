import math
from collections import Counter

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from torch.utils.flop_counter import flop_registry


class FullCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = 0
        self.unknown = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        out = func(*args, **kw)

        name = func._schema.name.split("::")[-1]
        packet = func._overloadpacket

        ys = [
            v
            for v in tree_flatten(out)[0]
            if isinstance(v, torch.Tensor) and v.is_floating_point()
        ]

        if not ys:
            return out

        n = ys[0].numel()
        a = args[0] if args else None
        k = 0

        # Fused scaled dot-product attention
        if (
            name.startswith("_scaled_dot_product_")
            and len(args) >= 3
            and all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in args[:3])
        ):
            q, key, v = args[:3]
            bhl = q.numel() // q.shape[-1]

            k = bhl * key.shape[-2] * (2 * q.shape[-1] + 2 * v.shape[-1] + 5)

        # Conv / MM / BMM / AddMM
        elif packet in flop_registry:
            k = flop_registry[packet](*args, **kw, out_val=out)

        # Native multi-head attention
        elif name == "_native_multi_head_attention":
            b, l, d = args[0].shape
            h = args[4]

            k = 8 * b * l * d * d + 4 * b * l * l * d + 5 * b * h * l * l

        elif name == "linear":
            k = 2 * n * args[1].shape[-1]

        elif name in ("mv", "addmv"):
            mat = args[0] if name == "mv" else args[1]
            k = 2 * n * mat.shape[-1]

        # Reduction
        elif name in ("sum", "mean", "prod", "cumsum", "cumprod"):
            k = a.numel() if a.is_floating_point() else 0

        # Softmax
        elif name in ("_softmax", "_log_softmax", "softmax", "log_softmax"):
            k = 5 * n

        # Normalization
        elif name in (
            "native_layer_norm",
            "native_group_norm",
            "layer_norm",
            "group_norm",
            "native_batch_norm",
            "_native_batch_norm_legit_no_training",
            "_native_batch_norm_legit",
            "batch_norm",
            "_batch_norm_with_update",
            "_batch_norm_no_update",
            "cudnn_batch_norm",
            "miopen_batch_norm",
        ):
            k = (8 if "layer_norm" in name or "group_norm" in name else 2) * n

        # Average pooling
        elif name.startswith("avg_pool"):
            kernel = args[1]
            k = n * (math.prod(kernel) if isinstance(kernel, (list, tuple)) else kernel)

        elif "adaptive_avg_pool" in name:
            k = a.numel() + n

        # ROI sampling / interpolation
        elif name == "grid_sampler_2d":
            k = (7 if args[2] == 0 else 0 if args[2] == 1 else 31) * n

        elif "upsample_bilinear" in name:
            k = 7 * n

        elif "upsample_nearest" in name:
            pass

        # Element-wise operations
        elif name.rstrip("_") in {
            "add",
            "sub",
            "rsub",
            "mul",
            "div",
            "true_divide",
            "reciprocal",
            "neg",
            "abs",
            "square",
            "pow",
            "sqrt",
            "rsqrt",
            "exp",
            "exp2",
            "log",
            "log2",
            "log10",
            "sin",
            "cos",
            "tanh",
            "erf",
            "floor",
            "ceil",
            "round",
            "remainder",
            "fmod",
            "maximum",
            "minimum",
            "clamp",
            "clamp_min",
            "clamp_max",
        }:
            k = n

        # Activation functions
        elif name.rstrip("_") in {
            "sigmoid",
            "silu",
            "relu",
            "relu6",
            "leaky_relu",
            "gelu",
            "hardsigmoid",
            "hardswish",
            "softplus",
            "mish",
            "lerp",
            "addcmul",
            "addcdiv",
            "log_sigmoid_forward",
        }:
            k = n * {
                "sigmoid": 4,
                "silu": 5,
                "gelu": 8,
                "hardsigmoid": 3,
                "hardswish": 4,
                "softplus": 3,
                "mish": 6,
                "lerp": 3,
                "addcmul": 2,
                "addcdiv": 2,
                "log_sigmoid_forward": 5,
            }.get(name.rstrip("_"), 1)

        elif name in {"linalg_vector_norm", "norm", "vector_norm"}:
            k = 2 * a.numel() + n

        elif name in {"var", "std", "var_mean", "std_mean"}:
            k = 4 * a.numel() + n

        # Data movement / indexing / comparison
        elif name.rstrip("_") in {
            "detach",
            "clone",
            "copy",
            "_to_copy",
            "to",
            "view",
            "_unsafe_view",
            "reshape",
            "reshape_alias",
            "_reshape_alias",
            "permute",
            "transpose",
            "t",
            "slice",
            "select",
            "narrow",
            "split",
            "split_with_sizes",
            "unbind",
            "squeeze",
            "unsqueeze",
            "expand",
            "repeat",
            "repeat_interleave",
            "cat",
            "stack",
            "contiguous",
            "alias",
            "as_strided",
            "empty",
            "empty_like",
            "empty_strided",
            "new_empty",
            "zeros",
            "zeros_like",
            "new_zeros",
            "ones",
            "ones_like",
            "new_ones",
            "full",
            "full_like",
            "new_full",
            "fill",
            "zero",
            "arange",
            "linspace",
            "index",
            "index_select",
            "gather",
            "take",
            "masked_select",
            "masked_fill",
            "where",
            "scatter",
            "constant_pad_nd",
            "reflection_pad2d",
            "replication_pad2d",
            "pixel_shuffle",
            "pixel_unshuffle",
            "flip",
            "roll",
            "max",
            "min",
            "amax",
            "amin",
            "max_pool2d",
            "max_pool2d_with_indices",
            "topk",
            "sort",
            "kthvalue",
            "median",
            "nonzero",
            "unfold",
            "im2col",
            "lift_fresh",
            "lift_fresh_copy",
        }:
            pass

        else:
            self.unknown[name] += 1

        self.ops += int(k)

        return out


@torch.no_grad()
def count_full_flops(model, inputs):

    with FullCounter() as counter:
        model(inputs)

    n = len(inputs["rgb_img"])

    return {
        "Full_FLOPs_G": counter.ops / n / 1e9,
        "Full_FLOPs_definition": (
            "ATen operator estimate, MAC=2; "
            "includes supported attention, arithmetic, "
            "normalization, pooling and sampling; "
            "excludes data movement, comparison/search, "
            "NMS and unrecognized operators."
        ),
        "Full_FLOPs_unaccounted_ops": dict(counter.unknown),
    }
