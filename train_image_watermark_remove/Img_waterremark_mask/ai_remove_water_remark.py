import os
import cv2
import numpy as np
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForCausalLM
from iopaint.model_manager import ModelManager
from iopaint.schema import HDStrategy, LDMSampler, InpaintRequest as Config
import torch
from loguru import logger
from enum import Enum
from pathlib import Path
from tqdm import tqdm

try:
    from cv2.typing import MatLike
except ImportError:
    MatLike = np.ndarray


class TaskType(str, Enum):
    OPEN_VOCAB_DETECTION = "<OPEN_VOCABULARY_DETECTION>"


def identify(task_prompt: TaskType, image: MatLike, text_input: str, model, processor, device: str):
    if not isinstance(task_prompt, TaskType):
        raise ValueError(f"task_prompt must be a TaskType, but {task_prompt} is of type {type(task_prompt)}")

    prompt = task_prompt.value if text_input is None else task_prompt.value + text_input
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=1024,
        early_stopping=False,
        do_sample=False,
        num_beams=3,
    )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(
        generated_text, task=task_prompt.value, image_size=(image.width, image.height)
    )


def get_watermark_mask(image: MatLike, model, processor, device: str, max_bbox_percent: float):
    text_input = "watermark"
    task_prompt = TaskType.OPEN_VOCAB_DETECTION
    parsed_answer = identify(task_prompt, image, text_input, model, processor, device)

    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)

    detection_key = "<OPEN_VOCABULARY_DETECTION>"
    if detection_key in parsed_answer and "bboxes" in parsed_answer[detection_key]:
        image_area = image.width * image.height
        for bbox in parsed_answer[detection_key]["bboxes"]:
            x1, y1, x2, y2 = map(int, bbox)
            # 增加面积阈值过滤（最小水印面积）
            min_bbox_area = 100  # 根据实际需求调整
            bbox_area = (x2 - x1) * (y2 - y1)
            if min_bbox_area < bbox_area <= (image_area * max_bbox_percent / 100):
                # 增加边界框位置约束（避免误检边缘区域）
                if x1 > 0 and y1 > 0 and x2 < image.width and y2 < image.height:
                    draw.rectangle([x1, y1, x2, y2], fill=255)
            else:
                logger.warning(f"Skipping invalid bounding box: {bbox}")
    return mask


def process_image_with_lama(image: MatLike, mask: MatLike, model_manager: ModelManager):
    config = Config(
        ldm_steps=100,
        ldm_sampler=LDMSampler.ddim,
        hd_strategy=HDStrategy.CROP,
        hd_strategy_crop_margin=64,
        hd_strategy_crop_trigger_size=800,
        hd_strategy_resize_limit=1600,
    )
    result = model_manager(image, mask, config)

    if result.dtype in [np.float64, np.float32]:
        result = np.clip(result, 0, 255).astype(np.uint8)

    return result


def make_region_transparent(image: Image.Image, mask: Image.Image):
    image = image.convert("RGBA")
    mask = mask.convert("L")
    transparent_image = Image.new("RGBA", image.size)
    for x in range(image.width):
        for y in range(image.height):
            if mask.getpixel((x, y)) > 0:
                transparent_image.putpixel((x, y), (0, 0, 0, 0))
            else:
                transparent_image.putpixel((x, y), image.getpixel((x, y)))
    return transparent_image


def process_images(
        input_path: str,
        output_path: str,
        overwrite: bool = False,
        transparent: bool = False,
        max_bbox_percent: float = 10.0,
        force_format: str = None,
):
    """
    处理图像去水印函数，支持单文件或目录批量处理

    Args:
        input_path (str): 输入文件路径或目录路径
        output_path (str): 输出文件路径或目录路径
        overwrite (bool): 是否覆盖已存在的文件
        transparent (bool): 是否将水印区域设为透明
        max_bbox_percent (float): 最大允许的水印区域百分比
        force_format (str): 强制输出格式（PNG/WEBP/JPG）
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # device = "cpu"
    florence_model = AutoModelForCausalLM.from_pretrained("microsoft/Florence-2-large", trust_remote_code=True).to(device).eval()
    florence_processor = AutoProcessor.from_pretrained("microsoft/Florence-2-large", trust_remote_code=True)
    logger.info("Florence-2 Model loaded")

    if not transparent:
        model_manager = ModelManager(name="lama", device=device)
        logger.info("LaMa model loaded")

    def handle_one(image_path: Path, output_file: Path):
        if output_file.exists() and not overwrite:
            logger.info(f"Skipping existing file: {output_file}")
            return

        image = Image.open(image_path).convert("RGB")
        mask_image = get_watermark_mask(image, florence_model, florence_processor, device, max_bbox_percent)

        if transparent:
            result_image = make_region_transparent(image, mask_image)
        else:
            # 确保输入图像是RGB格式
            lama_result = process_image_with_lama(np.array(image), np.array(mask_image), model_manager)
            # 使用PIL直接转换颜色空间（避免OpenCV干扰）
            result_image = Image.fromarray(lama_result).convert("RGB")

        # Determine input format
        if force_format:
            output_format = force_format.upper()
        elif transparent:
            output_format = "PNG"
        else:
            output_format = image_path.suffix[1:].upper()
            if output_format not in ["PNG", "WEBP", "JPG"]:
                output_format = "PNG"

        if output_format == "JPG":
            output_format = "JPEG"

        if transparent and output_format == "JPG":
            logger.warning("Transparency detected. Defaulting to PNG for transparency support.")
            output_format = "PNG"

        new_output_path = output_file.with_suffix(f".{output_format.lower()}")
        result_image.save(new_output_path, format=output_format)
        logger.info(f"Processed {image_path} -> {new_output_path}")

    if input_path.is_dir():
        if not output_path.exists():
            output_path.mkdir(parents=True)

        images = list(input_path.glob("*.[jp][pn]g")) + list(input_path.glob("*.webp"))
        total_images = len(images)

        for idx, image_path in enumerate(tqdm.tqdm(images, desc="Processing images")):
            output_file = output_path / image_path.name
            handle_one(image_path, output_file)
            progress = int((idx + 1) / total_images * 100)
            logger.info(f"Progress: {progress}%")

    else:
        output_file = output_path.with_suffix(".webp" if transparent else output_path.suffix)
        handle_one(input_path, output_file)
        logger.info("Processing completed.")


# 示例调用
if __name__ == "__main__":
    # 单张图片处理
    process_images(
        input_path="/data/input/page_2.png",
        output_path="/data/input/page_2_1.png",
        transparent=False,  # 或设置为 True 以生成透明水印
        max_bbox_percent=5.0,
        force_format="PNG"
    )

    # 批量处理目录
    # process_images(
    #     input_path="images/",
    #     output_path="input/",
    #     overwrite=True,
    #     transparent=True,
    #     max_bbox_percent=5.0
    # )
