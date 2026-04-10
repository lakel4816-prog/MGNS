# 假设 batch_h 是一个包含多个 ID 的张量
import torch
batch_h = torch.tensor([3733, 5916, 3964, 2710, 5126, 11267], device='cuda:0')

# 假设 visual_mapping_dict 是你的映射字典
visual_mapping_dict = {
    3733: 1000, 
    5916: 2000, 
    3964: 3000, 
    2710: 4000, 
    5126: 5000, 
    11267: 6000
}

# 使用列表推导式进行映射
new_batch_h = [visual_mapping_dict.get(id.item(), id.item()) for id in batch_h]
new_batch_h_tensor = torch.tensor(new_batch_h, device=batch_h.device)
# 输出结果
print("Mapped batch_h:",new_batch_h_tensor)
# print("Shape of batch_h:", batch_h.shape)
# print("Length of new_batch_h:", len(new_batch_h))
