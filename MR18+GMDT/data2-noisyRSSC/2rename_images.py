import os
import argparse
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def is_image_file(filename):
    """检查文件是否为图像文件"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp'}
    return os.path.splitext(filename)[1].lower() in image_extensions

def rename_images_in_directories(root_dir, start_number=1, dry_run=False):
    """
    重命名多个目录中的图像文件
    Args:
        root_dir: 根目录路径
        start_number: 起始编号
        dry_run: 试运行模式，只显示将要执行的操作而不实际执行
    """
    # 获取所有子目录
    subdirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    
    if not subdirs:
        logger.warning(f"在目录 {root_dir} 中没有找到子目录")
        return
    
    logger.info(f"找到 {len(subdirs)} 个子目录")
    
    # 收集所有图像文件
    all_image_files = []
    for subdir in subdirs:
        subdir_path = os.path.join(root_dir, subdir)
        image_files = [f for f in os.listdir(subdir_path) if is_image_file(f) and os.path.isfile(os.path.join(subdir_path, f))]
        
        for img_file in image_files:
            all_image_files.append((subdir, img_file))
    
    if not all_image_files:
        logger.warning("没有找到任何图像文件")
        return
    
    logger.info(f"找到 {len(all_image_files)} 个图像文件")
    
    # 按目录和文件名排序
    all_image_files.sort()
    
    # 重命名文件
    current_number = start_number
    renamed_count = 0
    
    for subdir, old_filename in all_image_files:
        subdir_path = os.path.join(root_dir, subdir)
        old_filepath = os.path.join(subdir_path, old_filename)
        
        # 获取文件扩展名
        _, ext = os.path.splitext(old_filename)
        
        # 生成新文件名
        new_filename = f"{current_number}{ext}"
        new_filepath = os.path.join(subdir_path, new_filename)
        
        # 检查新文件名是否已存在
        if os.path.exists(new_filepath):
            logger.warning(f"文件 {new_filepath} 已存在，跳过重命名 {old_filepath}")
            continue
        
        if dry_run:
            logger.info(f"[试运行] 将重命名: {old_filepath} -> {new_filepath}")
        else:
            try:
                os.rename(old_filepath, new_filepath)
                logger.info(f"重命名: {old_filename} -> {new_filename} 在目录 {subdir}")
                renamed_count += 1
            except Exception as e:
                logger.error(f"重命名 {old_filepath} 时出错: {str(e)}")
        
        current_number += 1
    
    logger.info(f"成功重命名 {renamed_count} 个文件")

def main():
    parser = argparse.ArgumentParser(description='批量重命名多个目录中的图像文件')
    parser.add_argument('root_dir', help='包含子目录的根目录路径')
    parser.add_argument('--start', type=int, default=1, help='起始编号 (默认: 1)')
    parser.add_argument('--dry-run', action='store_true', help='试运行模式，只显示将要执行的操作而不实际执行')
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.root_dir):
        logger.error(f"目录不存在: {args.root_dir}")
        return
    
    rename_images_in_directories(args.root_dir, args.start, args.dry_run)

if __name__ == "__main__":
    main()