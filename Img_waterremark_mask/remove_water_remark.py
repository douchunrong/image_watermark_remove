import cv2
import numpy as np
from pathlib import Path


def remove_watermark(*,
                     input_path: str,
                     output_path: str,
                     lower_threshold: int = 340,
                     upper_threshold: int = 400,
                     replace_color: tuple = (255, 255, 255)  # BGR格式颜色
                     ):
    """
    通过颜色阈值去除图片水印

    参数:
        input_path (str): 输入图片路径
        output_path (str): 输出图片路径
        lower_threshold (int): 颜色总和下限（默认640）
        upper_threshold (int): 颜色总和上限（默认740）
        replace_color (tuple): 替换颜色（BGR格式，默认白色）
    """
    from pathlib import Path

    # 读取图像
    image = cv2.imread(input_path)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {input_path}")

    # 处理图像
    processed_image = image.copy()
    height, width = image.shape[:2]

    for i in range(height):
        for j in range(width):
            pixel_sum = sum(image[i, j])  # BGR三个通道值之和
            if lower_threshold < pixel_sum < upper_threshold:
                processed_image[i, j] = replace_color

    # 保存处理后的图像
    success = cv2.imwrite(output_path, processed_image)
    if not success:
        raise RuntimeError(f"保存图片失败: {output_path}")
    return output_path


# 示例用法
if __name__ == "__main__":
    input_image = "/Users/apple/pyWork/Img_water_remark/data/input/page_1.png"
    output_image = "/Users/apple/pyWork/Img_water_remark/data/input/page_1_clean.png"

    try:
        result = remove_watermark(
            input_path=input_image,
            output_path=output_image,
            lower_threshold=665,
            upper_threshold=740
        )
        print(f"水印去除完成，已保存到: {result}")
    except Exception as e:
        print(f"处理失败: {e}")
