from PIL import Image
import os
test_dir = 'data/test'
for filename in os.listdir(test_dir):
    if filename.endswith('.png'):
        img = Image.open(os.path.join(test_dir, filename))
        print(f'图片 {filename}: 模式={img.mode}, 尺寸={img.size}')
        # 检查是否为全彩图
        if img.mode == 'RGB':
            print(f'{filename} 是全彩图（RGB模式）')
        elif img.mode == 'RGBA':
            print(f'{filename} 是带透明通道的全彩图（RGBA模式）')
        else:
            print(f'{filename} 不是全彩图，模式为{img.mode}')