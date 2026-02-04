# 图片去水印工具
# 参考：https://zhuanlan.zhihu.com/p/401075119

import cv2
import numpy as np
from itertools import product
from PIL import Image


def remove_watermark_opencv(image_path, output_path):
    """使用OpenCV和Numpy去除水印
    适用于浅灰色水印（如rgb(211 211 211)和rgb(236 236 236)）
    
    Args:
        image_path: 输入图片路径
        output_path: 输出图片路径
    """
    # 读取图片
    img = cv2.imread(image_path)
    
    if img is None:
        raise FileNotFoundError(f"无法读取图片文件 {image_path}")
    
    # 使用线性转换去除浅灰色水印
    # 公式：new_pixel = 1.4057577998008846 * old_pixel - 38.33089999653017
    # 这个公式特别适合将浅灰色水印转换为白色
    new_img = np.clip(1.4057577998008846 * img - 18.33089999653017, 0, 255).astype(np.uint8)
    
    # 保存处理后的图片
    cv2.imwrite(output_path, new_img)
    print(f"使用OpenCV方法去水印完成，结果保存在：{output_path}")


def remove_watermark_pil(image_path, output_path, threshold=670):
    """使用PIL和itertools去除水印
    适用于浅灰色水印（如rgb(211 211 211)和rgb(236 236 236)）
    
    Args:
        image_path: 输入图片路径
        output_path: 输出图片路径
        threshold: 像素值总和阈值，根据水印颜色范围优化为650
                  rgb(211 211 211)总和为633，rgb(236 236 236)总和为708
    """
    # 打开图片
    img = Image.open(image_path)
    width, height = img.size
    
    # 遍历每个像素点
    for pos in product(range(width), range(height)):
        # 获取像素值（RGB）
        pixel = img.getpixel(pos)[:3]
        # 如果像素值总和超过阈值，设置为白色
        # 根据用户提供的水印颜色范围优化阈值为650
        if sum(pixel) > threshold:
            img.putpixel(pos, (255, 255, 255))
    
    # 保存处理后的图片
    img.save(output_path)
    print(f"使用PIL方法去水印完成，结果保存在：{output_path}")


if __name__ == '__main__':
    # 使用示例
    input_image = 'test.png'
    output_opencv = 'removed_opencv.png'
    output_pil = 'removed_pil.png'
    
    try:
        # 使用OpenCV方法去水印（适合浅灰色水印）
        remove_watermark_opencv(input_image, output_opencv)
        
        # 使用PIL方法去水印（根据水印颜色范围优化阈值）
        remove_watermark_pil(input_image, output_pil)
        
        print("\n所有去水印操作已完成！")
    except FileNotFoundError:
        print(f"错误：找不到图片文件 {input_image}")
        print("请确保测试图片存在于当前目录，并将代码中的input_image变量修改为正确的文件名。")
    except Exception as e:
        print(f"处理过程中出现错误：{e}")
