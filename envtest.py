import torch
import torch_geometric
import torch_scatter
import torch_sparse
import torch_cluster
import pyg_lib

print("=" * 60)
print("PyTorch:", torch.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("cuDNN:", torch.backends.cudnn.version())

if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {prop.name}")
        print(f"  VRAM: {prop.total_memory / 1024**3:.2f} GB")
        print(f"  Compute capability: {prop.major}.{prop.minor}")

print("PyG:", torch_geometric.__version__)

# 基础 CUDA 计算
if torch.cuda.is_available():
    x = torch.randn(2048, 2048, device="cuda")
    y = x @ x.T
    print("CUDA matrix test:", y.shape, y.device)

# PyG 扩展测试
from torch_scatter import scatter_add
if torch.cuda.is_available():
    src = torch.tensor([1., 2., 3.], device="cuda")
    index = torch.tensor([0, 1, 0], device="cuda")
    out = scatter_add(src, index)
    print("torch_scatter CUDA test:", out)