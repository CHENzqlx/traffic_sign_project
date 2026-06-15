#数据预处理脚本

#导入模块
import pandas as pd                                     # 处理数据框架
import numpy as np                                      # 处理数值计算
import os                                               # 处理文件和目录
import shutil                                           # 复制文件
from sklearn.model_selection import train_test_split    # 划分数据集
import sys          

# 添加config路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#配置管理
class Config:
    DATA_DIR = './data'                                             #数据目录
    RAW_IMAGES_DIR = os.path.join(DATA_·DIR, 'images')               #原始图片目录
    ANNOTATIONS_CSV = os.path.join(DATA_DIR, 'annotations.csv')     #标注文件路径
    
    @classmethod
    def create_dirs(cls):
        """创建必要的目录"""
        dirs = [
            cls.DATA_DIR,
            os.path.join(cls.DATA_DIR, 'train'),
            os.path.join(cls.DATA_DIR, 'val'),
            os.path.join(cls.DATA_DIR, 'test'),
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
            print(f"创建目录: {dir_path}")

class DataPreprocessor:
    def __init__(self):
        self.data_dir = Config.DATA_DIR
        self.annotations_csv = Config.ANNOTATIONS_CSV
        self.images_dir = Config.RAW_IMAGES_DIR
        
        # 根据检查结果设置的列名
        self.file_column = 'file_name'
        self.class_column = 'category'
        
    def preprocess(self):
        """主预处理函数"""

        # 创建目录
        Config.create_dirs()
        
        # 1. 读取标注文件
        print("\n1. 读取标注文件...")
        if not os.path.exists(self.annotations_csv):
            raise FileNotFoundError(f"标注文件不存在: {self.annotations_csv}")
        
        df = pd.read_csv(self.annotations_csv)
        print(f"  总样本数: {len(df)}")
        print(f"  类别数量: {df[self.class_column].nunique()}")
        print(f"  类别范围: {df[self.class_column].min()} 到 {df[self.class_column].max()}")
        
        # 2. 检查图片是否存在
        print("\n2. 检查图片文件...")
        missing_images = []
        valid_indices = []
        
        for idx, row in df.iterrows():
            img_name = row[self.file_column]
            img_path = os.path.join(self.images_dir, img_name)
            
            if os.path.exists(img_path):
                valid_indices.append(idx)
            else:
                missing_images.append(img_name)
        
        if missing_images:
            print(f"  警告: {len(missing_images)} 张图片缺失")
            # 只保留有对应图片的行
            df = df.iloc[valid_indices].reset_index(drop=True)
            print(f"  剩余样本数: {len(df)}")
        
        # 3. 统计类别分布
        print("\n3. 统计类别分布...")
        class_counts = df[self.class_column].value_counts().sort_index()
        print(f"  最小样本数/类别: {class_counts.min()}")
        print(f"  最大样本数/类别: {class_counts.max()}")
        print(f"  平均样本数/类别: {class_counts.mean():.1f}")
        
        # 显示前10个类别的分布
        print(f"\n  前10个类别的分布:")
        for class_id, count in list(class_counts.items())[:10]:
            print(f"    类别 {class_id}: {count} 张")
        
        # 4. 划分数据集 (7:2:1)
        print("\n4. 划分数据集 (7:2:1)...")
        
        # 使用分层抽样确保每个类别在训练/验证/测试集中的比例一致
        train_val_df, test_df = train_test_split(
            df, 
            test_size=0.1, 
            stratify=df[self.class_column], 
            random_state=42
        )
        #划分训练集和验证集
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=0.222,  # 0.2 / (1 - 0.1) = 0.222
            stratify=train_val_df[self.class_column],
            random_state=42
        )
        
        print(f"  训练集: {len(train_df)} 张图片")
        print(f"  验证集: {len(val_df)} 张图片")
        print(f"  测试集: {len(test_df)} 张图片")
        
        # 5. 复制图片到对应目录
        print("\n5. 复制图片到对应目录...")
        splits = [
            ('train', train_df),
            ('val', val_df),
            ('test', test_df)
        ]
        #遍历每个划分，复制图片
        for split_name, split_df in splits:
            split_dir = os.path.join(self.data_dir, split_name)
            copied_count = 0

            for idx, row in split_df.iterrows():
                img_name = row[self.file_column]
                src_path = os.path.join(self.images_dir, img_name)
                dst_path = os.path.join(split_dir, img_name)
                
                if os.path.exists(src_path):
                    shutil.copy2(src_path, dst_path)
                    copied_count += 1
                else:
                    print(f"  警告: 图片不存在 - {src_path}")
            
            print(f"  {split_name}: 复制了 {copied_count} 张图片")
        
        # 6. 保存划分后的标注文件（使用标准列名）
        print("\n6. 保存划分后的标注文件...")
        
        # 重命名列名为标准名称，方便后续使用:将category改为class
        train_df_renamed = train_df.rename(columns={'category': 'class'})
        val_df_renamed = val_df.rename(columns={'category': 'class'})
        test_df_renamed = test_df.rename(columns={'category': 'class'})
        
        # 保存需要的列
        train_df_renamed[['file_name', 'class']].to_csv(
            os.path.join(self.data_dir, 'train_annotations.csv'), 
            index=False
        )
        val_df_renamed[['file_name', 'class']].to_csv(
            os.path.join(self.data_dir, 'val_annotations.csv'), 
            index=False
        )
        test_df_renamed[['file_name', 'class']].to_csv(
            os.path.join(self.data_dir, 'test_annotations.csv'), 
            index=False
        )
        
        # 7. 保存数据集信息
        self.save_dataset_info(train_df, val_df, test_df) 
        return train_df, val_df, test_df
    
    def save_dataset_info(self, train_df, val_df, test_df):
        """保存数据集统计信息"""
        info_file = os.path.join(self.data_dir, 'dataset_info.txt')
        
        with open(info_file, 'w') as f:
            f.write("交通标志数据集统计信息\n")
            f.write("=" * 40 + "\n")
            f.write(f"数据集来源: Chinese Traffic Signs\n")
            f.write(f"总样本数: {len(train_df) + len(val_df) + len(test_df)}\n")
            f.write(f"训练集: {len(train_df)} 张图片\n")
            f.write(f"验证集: {len(val_df)} 张图片\n")
            f.write(f"测试集: {len(test_df)} 张图片\n")
            f.write(f"类别数量: {train_df[self.class_column].nunique()}\n")
            f.write(f"类别范围: {train_df[self.class_column].min()} 到 {train_df[self.class_column].max()}\n\n")
            
            f.write("类别分布:\n")
            all_classes = pd.concat([
                train_df[self.class_column], 
                val_df[self.class_column], 
                test_df[self.class_column]
            ])
            class_counts = all_classes.value_counts().sort_index()
            
            for class_id, count in class_counts.items():
                f.write(f"  类别 {class_id}: {count} 张\n")
        
        print(f"  数据集信息保存到: {info_file}")

def main():
    preprocessor = DataPreprocessor()
    preprocessor.preprocess()
    
    # 验证处理结果
    print("\n验证处理结果:")
    
    # 检查生成的文件
    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(Config.DATA_DIR, split)
        csv_file = os.path.join(Config.DATA_DIR, f'{split}_annotations.csv')
        
        if os.path.exists(img_dir):
            img_count = len([f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            print(f"{split}: {img_count} 张图片")
        
        if os.path.exists(csv_file):
            df = pd.read_csv(csv_file)
            print(f"{split}_annotations.csv: {len(df)} 条记录")

if __name__ == "__main__":
    main()