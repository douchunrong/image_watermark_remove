from pathlib import Path
import shutil  # 用于复制文件

from pdf_to_img import pdf_to_images
from remove_water_remark import remove_watermark

# 主程序
if __name__ == '__main__':
    pdf_path = r'/Users/apple/pyWork/Img_water_remark/data/KYC & HKID_01304.pdf'
    output_folder = r'/Users/apple/pyWork/Img_water_remark/data/input'
    img_paths = pdf_to_images(pdf_path, output_folder)

    for img_path in img_paths:
        # 构造新路径（替换目录名）
        new_dir = str(Path(img_path).parent).replace("input", "output_no_watermark")
        new_file = Path(new_dir) / Path(img_path).name

        # 创建目标目录
        new_dir_path = Path(new_dir)
        new_dir_path.mkdir(parents=True, exist_ok=True)

        # 复制原始图片到新目录（可选）
        shutil.copy(img_path, new_file)

        # 去水印并保存到新路径
        remove_watermark(
            input_path=img_path,
            output_path=str(new_file),
            lower_threshold=645,
            upper_threshold=740
        )
        print(f"已保存: {new_file}")