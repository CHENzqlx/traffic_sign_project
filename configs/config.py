# ~/traffic_sign_project/configs/config.py
import os

class Config:
    # 项目根目录
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 数据路径
    DATA_DIR = os.path.join(ROOT_DIR, 'data')
    RAW_IMAGES_DIR = os.path.join(DATA_DIR, 'images')
    ANNOTATIONS_CSV = os.path.join(DATA_DIR, 'annotations.csv')
    
    # 输出目录
    CHECKPOINTS_DIR = os.path.join(ROOT_DIR, 'checkpoints')
    RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
    LOGS_DIR = os.path.join(ROOT_DIR, 'logs')
    
    # 训练参数
    BATCH_SIZE = 32
    IMG_SIZE = 224
    NUM_EPOCHS = 30
    LEARNING_RATE = 0.001
    NUM_WORKERS = 4
    
    # 模型参数
    NUM_CLASSES = 58
    
    # 设备配置
    USE_CUDA = True
    
    @classmethod
    def create_dirs(cls):
        """创建必要的目录"""
        dirs = [
            cls.DATA_DIR,
            cls.CHECKPOINTS_DIR,
            cls.RESULTS_DIR,
            cls.LOGS_DIR,
            os.path.join(cls.DATA_DIR, 'train'),
            os.path.join(cls.DATA_DIR, 'val'),
            os.path.join(cls.DATA_DIR, 'test'),
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
            print(f"创建目录: {dir_path}")

# 创建目录
Config.create_dirs()