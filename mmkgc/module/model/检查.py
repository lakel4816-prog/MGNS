import torch

# 加载保存的 edge_index.pt 文件
edge_index = torch.load('benchmarks/MKG-W/edge_index.pt')

# 输出 edge_index
print("edge_index:", edge_index)
print("edge_index shape:", edge_index.shape)
