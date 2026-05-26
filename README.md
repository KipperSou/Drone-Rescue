# Drone Rescue

本目录是从原始大创资料中整理出的 GitHub 上传版本，保留了项目源码、阶段文档、结项材料和演示素材索引。原始目录中包含大量训练数据、模型权重、压缩包、虚拟环境和打包产物，这些内容不建议直接上传到 GitHub。

## 项目简介

项目面向城市应急管理场景，使用无人机视频/图像作为输入，结合 YOLO 系列目标检测模型，对火情、交通事故等异常事件进行识别，并通过 PyQt5 桌面端提供登录、管理、检测结果展示和视频源接入界面。

## 目录结构

```text
.
├── src/newGUIproject/        # PyQt5 + YOLO 检测客户端源码
├── docs/progress/            # 阶段性计划、进度、说明材料
├── docs/final/               # 结题表、成果简介
├── docs/presentation/        # 项目展示和结项 PPT
├── assets/demo/              # 可上传的轻量演示图片
├── models/                   # 模型文件清单，不直接提交权重
├── data/                     # 数据集来源清单，不直接提交数据集
└── archive/                  # 原始大文件索引
```

## 运行环境

建议使用 Python 3.8-3.10，并单独创建虚拟环境。

主要依赖：

- PyQt5
- torch / torchvision
- opencv-python
- numpy
- pandas
- Pillow
- PyYAML
- tqdm
- requests
- psycopg2 或 psycopg2-binary

安装依赖示例：

```bash
pip install -r requirements.txt
```

## 启动方式

```bash
cd src/newGUIproject
python main.py
```

模型权重默认由程序从 `pt/` 或当前配置路径读取。由于权重文件通常较大，整理版未复制 `.pt` 文件；上传 GitHub 前可使用 Git LFS，或在 Release/网盘中提供模型下载链接。

## GitHub 上传建议

1. 上传 `src/`、`docs/`、`assets/`、`README.md`、`requirements.txt`、`.gitignore`。
2. 不直接上传训练数据集、虚拟环境、`dist/`、`build/`、`__pycache__/`、`.idea/`、视频原始素材、模型权重和压缩包。
3. 大文件处理方式：模型使用 Git LFS 或 Release；数据集写入 `data/dataset-source-index.csv` 并提供外部下载地址。
4. 上传前检查 `config/ip.json` 等配置文件，确认没有个人地址、数据库账号或敏感信息。

## 原始大文件索引

- `archive/large-files.csv`：原目录中超过 50MB 的大文件。
- `models/model-files.csv`：原 `newGUIproject/pt` 下模型权重清单。
- `data/dataset-source-index.csv`：原 `fire` 目录下数据集和训练相关目录清单。

