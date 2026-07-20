import os

import torch


DEFAULT_TORCH_NUM_THREADS = min(8, max(1, os.cpu_count() or 1))
DEFAULT_TORCH_NUM_INTEROP_THREADS = 1


def add_runtime_args(parser):
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--torch-num-threads", type=int, default=DEFAULT_TORCH_NUM_THREADS)
    parser.add_argument("--torch-num-interop-threads", type=int, default=DEFAULT_TORCH_NUM_INTEROP_THREADS)
    return parser


def configure_torch_runtime(args, device: torch.device) -> dict:
    if device.type == "cpu":
        if args.torch_num_threads > 0:
            torch.set_num_threads(args.torch_num_threads)
        if args.torch_num_interop_threads > 0:
            try:
                torch.set_num_interop_threads(args.torch_num_interop_threads)
            except RuntimeError:
                pass

    return runtime_metadata(args, device)


def runtime_metadata(args, device: torch.device) -> dict:
    return {
        "device": str(device),
        "num_workers": int(args.num_workers),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
    }


def dataloader_kwargs(args, device: torch.device) -> dict:
    kwargs = {
        "num_workers": max(0, int(args.num_workers)),
        # Current Roy training pipelines materialize their tensors directly on
        # the target device before constructing TensorDataset. CUDA tensors
        # cannot be pinned again by DataLoader.
        "pin_memory": False,
    }
    if kwargs["num_workers"] > 0:
        kwargs["persistent_workers"] = True
    return kwargs
