import fitz  # PyMuPDF
import cv2
import numpy as np


def pdf_to_images(pdf_path, output_folder, dpi=200) -> list:
    """
    将 PDF 文件转换为一系列 PNG 图像。

    参数:
        pdf_path (str): PDF 文件路径
        output_folder (str): 输出图像的文件夹路径
        dpi (int): 图像分辨率，默认为 200
    """
    img_paths = []
    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pixmap = page.get_pixmap(dpi=dpi)
        image_path = f"{output_folder}/KYC_page_{page_num + 1}.png"
        pixmap.save(image_path)
        img_paths.append(image_path)
    doc.close()
    return img_paths


if __name__ == "__main__":
    pdf_path = "/Users/apple/pyWork/Img_water_remark/data/KYC & HKID_01304.pdf"
    output_folder = "/Users/apple/pyWork/Img_water_remark/data/input"
    pdf_to_images(pdf_path, output_folder)
    # watermark_box = (x1, y1, x2, y2)
    # for image_path in glob.glob(f"{output_folder}/*.png"):
    #     output_path = image_path.replace(output_folder, "output_no_watermark")
    #     remove_watermark(image_path, output_path, watermark_box)
