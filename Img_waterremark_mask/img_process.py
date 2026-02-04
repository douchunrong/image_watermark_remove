import cv2
import numpy as np

# 读取图片
img = cv2.imread('data/input/KYC_page_1.png')
if img is None:
    raise ValueError("图片路径错误")

# 1. 转换为HSV，增强亮度（针对浅灰色水印）
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)
v = cv2.add(v, 30)  # 亮度+30，可根据实际调整（范围0-255）
v = np.clip(v, 0, 255)  # 防止溢出
hsv = cv2.merge((h, s, v))
img_bright = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

# 2. 增强对比度
alpha = 1.5  # 对比度系数（1=原图，>1增强）
beta = 10    # 亮度偏移
img_enhanced = cv2.convertScaleAbs(img_bright, alpha=alpha, beta=beta)

# 保存增强后的图片
cv2.imwrite('data/output/KYC_page_1_enhanced.png', img_enhanced)
print("预处理完成，增强后的图片已保存")