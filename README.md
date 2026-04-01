智慧化农业-水稻害虫目标检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ec2f4b1785e9455a9e9b86c5d5ff8d38.png)
，3156张，yolo和voc两种标注方式
10类，标注数量：
Asiatic Rice Borer: 亚洲稻螟 (716)
Brown Plant Hopper: 褐飞虱 (577)
Paddy Stem Maggot: 稻茎虫 (104)
Rice Gall Midge: 稻瘿蚊 (223)
Rice Leaf Caterpillar: 稻叶螟 (187)
Rice Leaf Hopper: 稻叶蝉 (294)
Rice Leaf Roller: 稻叶卷虫 (930)
Rice Water Weevil: 稻水象甲 (492)
Small Brown Plant Hopper: 小褐飞虱 (317)
Yellow Rice Borer: 黄稻螟 (307)
image num: 3156

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2e76dabd4b354aaf8967c50cdcd828c6.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/49fc5e3ca1454d8f9ec212aefb49f019.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e1b113cc50de4f26bf5651eb3e37c500.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0a6d4f37a84949d88218fad8e9893916.png)
###  水稻害虫目标检测数据集 (Rice Pest Detection Dataset)

| 属性 | 详细描述 |
| :--- | :--- |
| **数据集名称** | 水稻害虫目标检测数据集 |
| **图像总数** | 3,156 张 |
| **标注格式** | YOLO (.txt) / PASCAL VOC (.xml) |
| **类别数量** | 10 类 |
| **总标注框数** | 4,147 个 |
| **应用场景** | 智慧农业、病虫害预警、精准施药 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/86c00777839f4dd8a9b8e2d88dcb2e52.png)

###  类别分布统计

该数据集涵盖了水稻生长过程中最常见的10类害虫，样本分布较为均衡，但也存在一定的长尾分布（如稻叶卷虫数量较多，稻茎虫较少），适合训练模型识别不同尺度和形态的害虫。

| 类别 ID | 英文名称 | 中文名称 | 标注数量 | 备注 |
| :---: | :--- | :--- | :---: | :--- |
| 0 | `asiatic_rice_borer` | **亚洲稻螟** | 716 | 常见钻蛀性害虫 |
| 1 | `brown_plant_hopper` | **褐飞虱** | 577 | 迁飞性害虫，危害严重 |
| 2 | `paddy_stem_maggot` | **稻茎虫** | 104 | 样本较少，建议增强 |
| 3 | `rice_gall_midge` | **稻瘿蚊** | 223 | 幼虫危害生长点 |
| 4 | `rice_leaf_caterpillar`| **稻叶螟** | 187 | 啃食叶片 |
| 5 | `rice_leaf_hopper` | **稻叶蝉** | 294 | 吸食汁液 |
| 6 | `rice_leaf_roller` | **稻叶卷虫** | 930 | **数量最多**，卷叶危害 |
| 7 | `rice_water_weevil` | **稻水象甲** | 492 | 国际检疫性害虫 |
| 8 | `small_brown_plant_hopper`| **小褐飞虱** | 317 | 传播病毒病 |
| 9 | `yellow_rice_borer` | **黄稻螟** | 307 | 钻蛀茎秆 |

---

###  训练代码示例 (基于 YOLOv8)

以下代码使用 Ultralytics YOLOv8 框架。由于该数据集提供了 YOLO 格式标注，可以直接用于训练。

#### 1. 数据集配置文件 (`rice_pest.yaml`)
请在项目根目录创建此文件，用于指定数据路径和类别名称。

```yaml
# 数据集根路径
path: ./rice_pest_dataset  # 请修改为你的实际数据路径

# 训练集和验证集路径
train: images/train
val: images/val

# 类别数量
nc: 10

# 类别名称 (顺序需与标注文件一致)
names:
  0: asiatic_rice_borer
  1: brown_plant_hopper
  2: paddy_stem_maggot
  3: rice_gall_midge
  4: rice_leaf_caterpillar
  5: rice_leaf_hopper
  6: rice_leaf_roller
  7: rice_water_weevil
  8: small_brown_plant_hopper
  9: yellow_rice_borer
```

#### 2. Python 训练脚本 (`train.py`)

```python
from ultralytics import YOLO

def train_pest_detection():
    # 1. 加载预训练模型
    # 推荐使用 yolov8n.pt (速度快) 或 yolov8m.pt (精度高)
    model = YOLO('yolov8n.pt')

    # 2. 开始训练
    results = model.train(
        data='rice_pest.yaml',  # 指定配置文件
        epochs=300,             # 训练轮数 (建议300轮以上以收敛)
        imgsz=640,              # 图像尺寸
        batch=16,               # 批次大小 (根据显存调整)
        device=0,               # 使用GPU设备 (0表示第一张显卡)
        workers=8,              # 数据加载线程数
        name='rice_pest_yolov8',# 实验名称
        patience=50,            # 早停机制 (50轮无提升则停止)
        augment=True            # 开启数据增强 (针对小目标害虫很重要)
    )

    print("训练完成！模型保存在 runs/detect/rice_pest_yolov8/weights/best.pt")

if __name__ == '__main__':
    train_pest_detection()
```

#### 3. 命令行训练 (可选)

如果你更喜欢使用终端命令，可以直接运行：

```bash
yolo detect train data=rice_pest.yaml model=yolov8n.pt epochs=300 imgsz=640
```

###  训练建议

- **数据增强**：由于 `paddy_stem_maggot` (稻茎虫) 等类别样本较少（仅104个），建议在训练配置中开启 `mosaic` 和 `mixup` 增强，或者在 `rice_pest.yaml` 中设置 `hsv_h`, `hsv_s`, `hsv_v` 等参数以增加样本多样性。
- **小目标检测**：水稻害虫通常较小，如果遇到检测精度不足的问题，可以尝试使用更大的输入尺寸（如 `imgsz=1280`）或更换更大的模型（如 `yolov8l.pt`）。

水稻害虫数据集（10类害虫，YOLO/VOC格式），需要结合 **深度学习模型（YOLOv11）** 和 **图形用户界面（GUI）** 两部分来实现。

以下是详细的构建步骤和技术方案：

### 一、技术栈选择

- **模型框架：** YOLOv11（由 Ultralytics 发布，目前是YOLO系列的最新版本之一，速度快、精度高）。
- **GUI开发：** PyQt5 或 PySide6（用于构建截图中的那种带有按钮、标签和表格的桌面窗口）。
- **核心依赖库：** `ultralytics` (YOLO), `opencv-python` (图像处理), `pandas` (表格显示), `numpy` (数值计算)。

---

### 二、构建步骤详解

#### 1. 环境配置
首先需要安装必要的 Python 库。
```bash
pip install ultralytics PyQt5 opencv-python pandas
```

#### 2. 数据集准备
你需要将你下载的数据集整理成 YOLO 训练的标准格式。
- **目录结构：**
  ```text
  rice_pest_dataset/
  ├── images/
  │   ├── train/
  │   ├── val/
  │   └── test/
  └── labels/
      ├── train/
      ├── val/
      └── test/
  ```
- **数据配置文件 (`rice_pest.yaml`)：**
  你需要创建一个 YAML 文件来告诉模型你的数据在哪里以及有哪些类别。
  ```yaml
  # rice_pest.yaml
  path: ./rice_pest_dataset  # 数据集根目录
  train: images/train         # 训练集图片路径
  val: images/val             # 验证集图片路径
  nc: 10                      # 类别数量
  names: 
      0: asiatic_rice_borer
      1: brown_plant_hopper
      2: paddy_stem_maggot
      3: rice_gall_midge
      4: rice_leaf_caterpillar
      5: rice_leaf_hopper
      6: rice_leaf_roller
      7: rice_water_weevil
      8: small_brown_plant_hopper
      9: yellow_rice_borer
  ```

#### 3. 模型训练
使用 Ultralytics 的 API 进行训练。由于截图中显示的是 YOLOv11，你可以直接指定模型版本。
```python
from ultralytics import YOLO

# 加载预训练的 YOLOv11 模型
model = YOLO('yolov11n.pt')  # 或者 yolov11s.pt, yolov11m.pt 等

# 开始训练
results = model.train(
    data='rice_pest.yaml',    # 指向你的数据配置文件
    epochs=100,               # 训练轮数
    imgsz=640,                # 图像尺寸
    batch=16,                 # 批次大小
    name='rice_pest_detect'   # 实验名称
)

# 训练完成后，权重文件通常保存在 runs/train/rice_pest_detect/weights/best.pt
```

#### 4. GUI 界面开发 (PyQt5)
这部分代码用于生成截图中那样的窗口。主要包含：
- **布局设计：** 左侧显示图片，右侧设置文件导入和结果显示。
- **逻辑实现：** 实现“选择文件”、“检测”、“保存”等功能。

**核心代码框架示例：**

```python
import sys
import cv2
import pandas as pd
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton, 
                             QVBoxLayout, QWidget, QFileDialog, QTextEdit, QTableWidget, QTableWidgetItem)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
from ultralytics import YOLO

class PestDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLOv11的水稻害虫检测系统")
        self.setGeometry(100, 100, 1200, 800)

        # 1. 加载训练好的模型
        self.model = YOLO('runs/train/rice_pest_detect/weights/best.pt') 

        # 2. 初始化界面组件 (对应截图中的布局)
        self.initUI()

    def initUI(self):
        central_widget = QWidget()
        main_layout = QVBoxLayout()

        # --- 顶部：图片显示区域 ---
        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.image_label)

        # --- 底部：功能与结果区域 ---
        # 这里可以添加按钮和表格 (代码省略部分布局细节)
        
        # "选择图片" 按钮
        btn_select = QPushButton("请选择图片文件")
        btn_select.clicked.connect(self.select_image)
        main_layout.addWidget(btn_select)

        # "检测" 按钮
        btn_detect = QPushButton("开始检测")
        btn_detect.clicked.connect(self.run_detection)
        main_layout.addWidget(btn_detect)

        # 结果表格 (显示序号、类别、置信度、坐标)
        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(['序号', '文件路径', '类别', '置信度', '坐标位置'])
        main_layout.addWidget(self.table)

        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

    def select_image(self):
        # 打开文件对话框选择图片
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg *.bmp *.jpeg)")
        if file_path:
            self.current_image_path = file_path
            # 在界面上显示图片
            pixmap = QPixmap(file_path)
            self.image_label.setPixmap(pixmap.scaled(640, 480, Qt.KeepAspectRatio))

    def run_detection(self):
        if not hasattr(self, 'current_image_path'):
            return

        # 读取图片
        img = cv2.imread(self.current_image_path)
        # 调用 YOLO 模型进行推理
        results = self.model(img)

        # 5. 后处理与结果显示
        # 遍历检测结果
        for result in results:
            boxes = result.boxes  # 检测框
            # 在图片上绘制框 (对应截图中的蓝色框)
            for i, box in enumerate(boxes):
                # 获取坐标
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                # 获取类别和置信度
                cls_id = int(box.cls[0])
                conf = box.conf[0]
                label = f"{result.names[cls_id]} {conf:.2f}"

                # 使用 OpenCV 在图像上绘制
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

                # 将结果添加到表格中
                row_count = self.table.rowCount()
                self.table.insertRow(row_count)
                self.table.setItem(row_count, 0, QTableWidgetItem(str(i+1)))
                self.table.setItem(row_count, 1, QTableWidgetItem(self.current_image_path))
                self.table.setItem(row_count, 2, QTableWidgetItem(result.names[cls_id]))
                self.table.setItem(row_count, 3, QTableWidgetItem(f"{conf:.2f}"))
                self.table.setItem(row_count, 4, QTableWidgetItem(f"[{x1}, {y1}, {x2}, {y2}]"))

        # 将带有检测框的图片显示回界面
        rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        p = convert_to_Qt_format.scaled(640, 480, Qt.KeepAspectRatio)
        self.image_label.setPixmap(QPixmap.fromImage(p))

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = PestDetectionApp()
    window.show()
    sys.exit(app.exec_())
```

### 三、关键点解析

1.  **模型推理 (`results = self.model(img)`):**
    -   这是核心。YOLOv11 模型会自动处理图像的预处理（缩放、归一化）。
    -   `results` 对象中包含了所有检测到的目标的坐标 (`xyxy`)、类别 (`cls`) 和置信度 (`conf`)。

2.  **OpenCV 绘图:**
    -   截图中的蓝色矩形框是使用 OpenCV 的 `cv2.rectangle` 函数绘制的。
    -   文字标签是使用 `cv2.putText` 绘制的。

3.  **PyQt 表格更新:**
    -   截图左下角的表格是 `QTableWidget`。
    -   每检测到一个害虫，就调用 `insertRow` 插入一行，并填入类别名称和坐标信息。

4.  **数据格式转换:**
    -   OpenCV 读取的是 BGR 格式，而 PyQt 显示需要 RGB 格式，所以代码中需要做 `cvtColor` 转换。

图像显示、检测框标注、置信度显示以及结果表格的动态更新。
