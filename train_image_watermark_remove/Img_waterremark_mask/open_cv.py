import cv2
import numpy as np


def generate_diag_watermark_mask(img_path, mask_output_path):
    # 1. 读取图片并预处理（降噪+增强文本边缘）
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"无法读取图片：{img_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 关键：先降噪（避免杂点干扰），再增强文本对比度
    gray = cv2.GaussianBlur(gray, (3, 3), 0)  # 高斯模糊降噪
    # 自适应阈值二值化（比固定阈值更适配文档类图片）
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, blockSize=15, C=3
    )

    # 2. 检测斜向文本区域（MSER：专门找重复的文本块）
    mser = cv2.MSER_create()
    regions, _ = mser.detectRegions(binary)
    mser_mask = np.zeros_like(gray)
    for region in regions:
        # 筛选斜向的文本区域（通过外接矩形的角度判断）
        x, y, w, h = cv2.boundingRect(region)
        # 计算区域的宽高比（水印文本是长条斜向，宽高比≠1）
        if 2 < w / h < 10 or 2 < h / w < 10:
            # 绘制文本区域到掩码
            cv2.rectangle(mser_mask, (x, y), (x + w, y + h), 255, -1)

    # 3. 宽松的霍夫线变换（捕捉所有斜向线条）
    edges = cv2.Canny(binary, 30, 100)  # 降低边缘检测阈值
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=20,  # 原50→降低到20，捕捉更多弱线条
        minLineLength=15,  # 原30→缩短，捕捉短水印线条
        maxLineGap=20,  # 原10→增大，允许线条间隙
    )
    line_mask = np.zeros_like(gray)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # 计算线条角度（覆盖所有斜向：-80~-10° 或 10~80°）
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            if (-80 < angle < -10) or (10 < angle < 80):
                cv2.line(line_mask, (x1, y1), (x2, y2), 255, thickness=10)

    # 4. 合并MSER文本掩码+霍夫线掩码（互补覆盖所有水印）
    combined_mask = cv2.bitwise_or(mser_mask, line_mask)

    # 5. 形态学填充（关键：把零散的水印区域连成整体）
    # 膨胀+闭运算：填充水印间隙，覆盖所有重复水印
    kernel = np.ones((8, 8), np.uint8)  # 更大的核，覆盖更多区域
    combined_mask = cv2.dilate(combined_mask, kernel, iterations=3)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 6. 最终掩码（过滤掉过大的区域，避免覆盖证件内容）
    final_mask = np.zeros_like(gray)
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # 筛选中等大小的区域（水印区域，排除杂点和证件大区域）
        if 500 < area < 50000:
            cv2.drawContours(final_mask, [cnt], -1, 255, -1)

    # 保存掩码
    cv2.imwrite(mask_output_path, final_mask)
    print(f"掩码生成完成！保存到：{mask_output_path}")
    return final_mask


# 执行生成
generate_diag_watermark_mask(
    img_path='data/input/KYC_page_1.png',
    mask_output_path='data/output/watermark_mask_all.png'
)