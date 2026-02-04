import torch
import sys
sys.path.insert(0, 'code')
from generator_model import Generator
import settings

# 创建模型
model = Generator().to(settings.DEVICE)

# 加载检查点
checkpoint_path = 'code/checkpoints/gen.pth.tar'
checkpoint = torch.load(checkpoint_path, map_location=settings.DEVICE)
model.load_state_dict(checkpoint['state_dict'])
print(f"成功从 {checkpoint_path} 加载模型")

# 创建一个测试输入张量
input_tensor = torch.randn(1, 3, 256, 256).to(settings.DEVICE)

# 推理
with torch.no_grad():
    with torch.amp.autocast('cpu'):
        coarse_output, fine_output = model(input_tensor)

print(f"输入张量形状: {input_tensor.shape}")
print(f"粗输出张量形状: {coarse_output.shape}")
print(f"精输出张量形状: {fine_output.shape}")
print(f"粗输出数据类型: {coarse_output.dtype}")
print(f"精输出数据类型: {fine_output.dtype}")

# 检查是否可以进行反归一化
fine_output_np = (fine_output * 0.5 + 0.5).clamp(0, 1).cpu().numpy()
print(f"反归一化后的形状: {fine_output_np.shape}")
print(f"反归一化后的最小值: {fine_output_np.min()}")
print(f"反归一化后的最大值: {fine_output_np.max()}")

print("测试成功!")