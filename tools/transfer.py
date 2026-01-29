import os
from osgeo import gdal
from PIL import Image
import numpy as np


def find_common_prefixes(images_folder, dsm_folder, masks_folder):
    """
    找到三个文件夹中前 48 个字符相同的文件名前缀。

    Args:
    - images_folder (str): Images 文件夹路径。
    - dsm_folder (str): DSM 文件夹路径。
    - masks_folder (str): Masks 文件夹路径。

    Returns:
    - common_prefixes (set): 前 48 个字符相同的文件名前缀集合。
    """
    images_prefixes = {file[:48] for file in os.listdir(images_folder) if file.lower().endswith("_img.tif")}
    dsm_prefixes = {file[:48] for file in os.listdir(dsm_folder) if file.lower().endswith("_dsm.tif")}
    masks_prefixes = {file[:48] for file in os.listdir(masks_folder) if file.lower().endswith("_gt.png")}

    # 取交集
    return images_prefixes & dsm_prefixes & masks_prefixes


def read_tif_as_array(file_path):
    """
    读取单波段或多波段的 .tif 文件并返回 NumPy 数组。

    Args:
    - file_path (str): .tif 文件路径。

    Returns:
    - image_array (numpy.ndarray): 图像数组。
    """
    dataset = gdal.Open(file_path)
    if not dataset:
        raise ValueError(f"无法打开文件：{file_path}")

    try:
        # 如果是单波段图像
        if dataset.RasterCount == 1:
            image_array = dataset.GetRasterBand(1).ReadAsArray()
            # 将灰度图扩展为伪 RGB
            image_array = np.stack([image_array] * 3, axis=-1)
        else:
            # 多波段图像：取前三个波段合成 RGB
            bands = [dataset.GetRasterBand(i + 1).ReadAsArray() for i in range(3)]
            image_array = np.dstack(bands)

        # 归一化到 0-255 范围
        return np.clip(image_array, 0, 255).astype(np.uint8)
    finally:
        dataset = None


def add_padding(array, padding_width, color=(0, 0, 0)):
    """
    为图像数组添加间隔。

    Args:
    - array (numpy.ndarray): 图像数组。
    - padding_width (int): 间隔宽度。
    - color (tuple): 间隔颜色，默认为黑色。

    Returns:
    - padded_array (numpy.ndarray): 带间隔的图像数组。
    """
    height = array.shape[0]
    padding = np.full((height, padding_width, 3), color, dtype=np.uint8)
    return padding


def concatenate_with_spacing(images_array, dsm_array, masks_array, spacing=10):
    """
    横向拼接三张图片，并在每张图片之间添加间隔。

    Args:
    - images_array (numpy.ndarray): 第一张图像数组。
    - dsm_array (numpy.ndarray): 第二张图像数组。
    - masks_array (numpy.ndarray): 第三张图像数组。
    - spacing (int): 间隔宽度。

    Returns:
    - concatenated (numpy.ndarray): 拼接后的图像数组。
    """
    padding = add_padding(images_array, spacing)
    concatenated = np.hstack([images_array, padding, dsm_array, padding, masks_array])
    return concatenated


def concatenate_and_save(common_prefixes, images_folder, dsm_folder, masks_folder, output_folder):
    """
    将三个文件夹中同名图片横向拼接并保存。

    Args:
    - common_prefixes (set): 同名图片的前缀集合。
    - images_folder (str): Images 文件夹路径。
    - dsm_folder (str): DSM 文件夹路径。
    - masks_folder (str): Masks 文件夹路径。
    - output_folder (str): 输出文件夹路径。
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for prefix in common_prefixes:
        try:
            # 构建文件路径
            images_path = os.path.join(images_folder, prefix + "_img.tif")
            dsm_path = os.path.join(dsm_folder, prefix + "_dsm.tif")
            masks_path = os.path.join(masks_folder, prefix + "_gt.png")

            # 读取图像
            images_array = read_tif_as_array(images_path)
            dsm_array = read_tif_as_array(dsm_path)
            masks_array = np.array(Image.open(masks_path))
            # 将 masks 转为伪 RGB
            masks_array = np.stack([masks_array] * 3, axis=-1)

            # 拼接图像
            concatenated = concatenate_with_spacing(images_array, dsm_array, masks_array, spacing=10)

            # 保存拼接结果
            output_path = os.path.join(output_folder, prefix + "_concat.png")
            Image.fromarray(concatenated).save(output_path)
            print(f"已保存拼接图像：{output_path}")
        except Exception as e:
            print(f"处理 {prefix} 时出错：{e}")


# 定义文件夹路径
train_folders = {
    "images": r"D:\MIEFNet-mainZ\MIEFNet-mainZ\data\N3C_California\train\images_512_new",
    "dsm": r"D:\MIEFNet-mainZ\MIEFNet-mainZ\data\N3C_California\train\dsm_512_new",
    "masks": r"D:\MIEFNet-mainZ\MIEFNet-mainZ\data\N3C_California\train\masks_512_new",
    "output": r"D:\MIEFNet-mainZ\MIEFNet-mainZ\data\N3C_California\train\concat",
}

test_folders = {
    "images": r"D:\MIEFNet-mainZ\MIEFNet-mainZ\data\N3C_California\test\images_512_new",
    "dsm": r"D:\MIEFNet-mainZ\MIEFNet-mainZ\data\N3C_California\test\dsm_512_new",
    "masks": r"D:\MIEFNet-mainZ\MIEFNet-mainZ\data\N3C_California\test\masks_512_new",
    "output": r"D:\MIEFNet-mainZ\MIEFNet-mainZ\data\N3C_California\test\concat",
}

# 找到同名图片前缀
train_common_prefixes = find_common_prefixes(train_folders["images"], train_folders["dsm"], train_folders["masks"])
test_common_prefixes = find_common_prefixes(test_folders["images"], test_folders["dsm"], test_folders["masks"])

# 拼接并保存
concatenate_and_save(train_common_prefixes, train_folders["images"], train_folders["dsm"], train_folders["masks"], train_folders["output"])
concatenate_and_save(test_common_prefixes, test_folders["images"], test_folders["dsm"], test_folders["masks"], test_folders["output"])
