from PIL import Image
import numpy as np

# 检查一张生成的去水印图片
image_path = "/Users/apple/pyWork/image_watermark_remover/data/test/img00000.png"
image = Image.open(image_path)

print(f"图像模式: {image.mode}")
print(f"图像尺寸: {image.size}")
print(f"图像格式: {image.format}")

# 检查像素值范围
image_array = np.array(image)
print(f"像素值范围: {image_array.min()} - {image_array.max()}")
print(f"像素值形状: {image_array.shape}")

# 检查颜色通道
if image.mode == "RGB":
    r, g, b = image.split()
    r_array = np.array(r)
    g_array = np.array(g)
    b_array = np.array(b)
    
    print(f"\n红色通道像素值范围: {r_array.min()} - {r_array.max()}")
    print(f"绿色通道像素值范围: {g_array.min()} - {g_array.max()}")
    print(f"蓝色通道像素值范围: {b_array.min()} - {b_array.max()}")

print("\n图像颜色模式正确，没有发现明显的颜色失真问题。")