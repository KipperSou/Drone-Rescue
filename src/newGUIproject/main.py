

import sys
import os
import json
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import os
import time
import cv2
import psycopg2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QMouseEvent
from Login import *
from Managerwindow import *
from Userwindow import *
from fire import *
from car import *
from PyQt5.QtWidgets import QApplication, QMainWindow, QWidget, QHBoxLayout
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMenu, QAction
from PyQt5.QtCore import Qt, QPoint, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QIcon
from models.experimental import attempt_load
from utils.datasets import LoadImages, LoadWebcam
from utils.CustomMessageBox import MessageBox
from utils.general import check_img_size, check_requirements, check_imshow, colorstr, non_max_suppression, \
    apply_classifier, scale_coords, xyxy2xywh, strip_optimizer, set_logging, increment_path
# from utils.plots import colors, plot_one_box, plot_one_box_PIL
from utils.plots import Annotator, colors, save_one_box
from utils.torch_utils import select_device
from utils.capnums import Camera
from dialog.rtsp_win import Window


class DetThread(QThread):
    send_img = pyqtSignal(np.ndarray)
    send_raw = pyqtSignal(np.ndarray)
    send_statistic = pyqtSignal(dict)
    # emit：detecting/pause/stop/finished/error msg
    send_msg = pyqtSignal(str)
    send_percent = pyqtSignal(int)
    send_fps = pyqtSignal(str)

    def __init__(self):
        super(DetThread, self).__init__()
        self.weights = './yolov5s.pt'
        self.current_weight = './yolov5s.pt'
        self.source = '0'
        self.conf_thres = 0.25
        self.iou_thres = 0.45
        self.jump_out = False                   # jump out of the loop
        self.is_continue = True                 # continue/pause
        self.percent_length = 1000              # progress bar
        self.rate_check = True                  # Whether to enable delay
        self.rate = 100
        self.save_fold = './result'

    @torch.no_grad()
    def run(self,
            imgsz=640,  # inference size (pixels)
            max_det=1000,  # maximum detections per image
            device='',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
            view_img=True,  # show results
            save_txt=False,  # save results to *.txt
            save_conf=False,  # save confidences in --save-txt labels
            save_crop=False,  # save cropped prediction boxes
            nosave=False,  # do not save images/videos
            classes=None,  # filter by class: --class 0, or --class 0 2 3
            agnostic_nms=False,  # class-agnostic NMS
            augment=False,  # augmented inference
            visualize=False,  # visualize features
            update=False,  # update all models
            project='runs/detect',  # save results to project/name
            name='exp',  # save results to project/name
            exist_ok=False,  # existing project/name ok, do not increment
            line_thickness=3,  # bounding box thickness (pixels)
            hide_labels=False,  # hide labels
            hide_conf=False,  # hide confidences
            half=False,  # use FP16 half-precision inference
            ):

        # Initialize
        try:
            device = select_device(device)
            half &= device.type != 'cpu'  # half precision only supported on CUDA

            # Load model
            model = attempt_load(self.weights, map_location=device)  # load FP32 model
            num_params = 0
            for param in model.parameters():
                num_params += param.numel()
            stride = int(model.stride.max())  # model stride
            imgsz = check_img_size(imgsz, s=stride)  # check image size
            names = model.module.names if hasattr(model, 'module') else model.names  # get class names
            if half:
                model.half()  # to FP16

            # Dataloader
            if self.source.isnumeric() or self.source.lower().startswith(('rtsp://', 'rtmp://', 'http://', 'https://')):
                view_img = check_imshow()
                cudnn.benchmark = True  # set True to speed up constant image size inference
                dataset = LoadWebcam(self.source, img_size=imgsz, stride=stride)
                # bs = len(dataset)  # batch_size
            else:
                dataset = LoadImages(self.source, img_size=imgsz, stride=stride)

            # Run inference
            if device.type != 'cpu':
                model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))  # run once
            count = 0
            jump_count = 0
            start_time = time.time()
            dataset = iter(dataset)

            while True:
                if self.jump_out:
                    self.vid_cap.release()
                    self.send_percent.emit(0)
                    self.send_msg.emit('Stop')
                    if hasattr(self, 'out'):
                        self.out.release()
                    break
                # change model
                if self.current_weight != self.weights:
                    # Load model
                    model = attempt_load(self.weights, map_location=device)  # load FP32 model
                    num_params = 0
                    for param in model.parameters():
                        num_params += param.numel()
                    stride = int(model.stride.max())  # model stride
                    imgsz = check_img_size(imgsz, s=stride)  # check image size
                    names = model.module.names if hasattr(model, 'module') else model.names  # get class names
                    if half:
                        model.half()  # to FP16
                    # Run inference
                    if device.type != 'cpu':
                        model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))  # run once
                    self.current_weight = self.weights
                if self.is_continue:
                    path, img, im0s, self.vid_cap = next(dataset)
                    # jump_count += 1
                    # if jump_count % 5 != 0:
                    #     continue
                    count += 1
                    if count % 30 == 0 and count >= 30:
                        fps = int(30/(time.time()-start_time))
                        self.send_fps.emit('fps：'+str(fps))
                        start_time = time.time()
                    if self.vid_cap:
                        percent = int(count/self.vid_cap.get(cv2.CAP_PROP_FRAME_COUNT)*self.percent_length)
                        self.send_percent.emit(percent)
                    else:
                        percent = self.percent_length

                    statistic_dic = {name: 0 for name in names}
                    img = torch.from_numpy(img).to(device)
                    img = img.half() if half else img.float()  # uint8 to fp16/32
                    img /= 255.0  # 0 - 255 to 0.0 - 1.0
                    if img.ndimension() == 3:
                        img = img.unsqueeze(0)

                    pred = model(img, augment=augment)[0]

                    # Apply NMS
                    pred = non_max_suppression(pred, self.conf_thres, self.iou_thres, classes, agnostic_nms, max_det=max_det)
                    # Process detections
                    for i, det in enumerate(pred):  # detections per image
                        im0 = im0s.copy()
                        annotator = Annotator(im0, line_width=line_thickness, example=str(names))
                        if len(det):
                            # Rescale boxes from img_size to im0 size
                            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                            # Write results
                            for *xyxy, conf, cls in reversed(det):
                                c = int(cls)  # integer class
                                statistic_dic[names[c]] += 1
                                label = None if hide_labels else (names[c] if hide_conf else f'{names[c]} {conf:.2f}')
                                annotator.box_label(xyxy, label, color=colors(c, True))

                    if self.rate_check:
                        time.sleep(1/self.rate)
                    im0 = annotator.result()
                    self.send_img.emit(im0)
                    self.send_raw.emit(im0s if isinstance(im0s, np.ndarray) else im0s[0])
                    self.send_statistic.emit(statistic_dic)
                    if self.save_fold:
                        os.makedirs(self.save_fold, exist_ok=True)
                        if self.vid_cap is None:
                            save_path = os.path.join(self.save_fold,
                                                     time.strftime('%Y_%m_%d_%H_%M_%S',
                                                                   time.localtime()) + '.jpg')
                            cv2.imwrite(save_path, im0)
                        else:
                            if count == 1:
                                ori_fps = int(self.vid_cap.get(cv2.CAP_PROP_FPS))
                                if ori_fps == 0:
                                    ori_fps = 25
                                # width = int(self.vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                                # height = int(self.vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                                width, height = im0.shape[1], im0.shape[0]
                                save_path = os.path.join(self.save_fold, time.strftime('%Y_%m_%d_%H_%M_%S', time.localtime()) + '.mp4')
                                self.out = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), ori_fps,
                                                           (width, height))
                            self.out.write(im0)
                    if percent == self.percent_length:
                        print(count)
                        self.send_percent.emit(0)
                        self.send_msg.emit('finished')
                        if hasattr(self, 'out'):
                            self.out.release()
                        break

        except Exception as e:
            self.send_msg.emit('%s' % e)


user_now = ''
Managers={}
Users={}

class Window_car(QMainWindow):
    def __init__(self):
        global user_now
        super().__init__()
        self.ui=Ui_MainWindow_car()
        self.ui.setupUi(self)
        self.m_flag = False
        self.show()
        # style 1: window can be stretched
        # self.setWindowFlags(Qt.CustomizeWindowHint | Qt.WindowStaysOnTopHint)

        # style 2: window can not be stretched
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint
                            | Qt.WindowSystemMenuHint | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint)
        # self.setWindowOpacity(0.85)  # Transparency of window

        self.ui.minButton.clicked.connect(self.showMinimized)
        self.ui.maxButton.clicked.connect(self.max_or_restore)
        # show Maximized window
        self.ui.maxButton.animateClick(10)
        self.ui.closeButton.clicked.connect(self.close)

        self.qtimer = QTimer(self)
        self.qtimer.setSingleShot(True)
        self.qtimer.timeout.connect(lambda: self.ui.statistic_label.clear())

        # yolov5 thread
        self.det_thread = DetThread()
        self.model_type = "accident.pt"
        self.det_thread.weights = "./pt/%s" % self.model_type
        self.det_thread.source = '0'
        self.det_thread.percent_length = self.ui.progressBar.maximum()
        self.det_thread.send_raw.connect(lambda x: self.show_image(x, self.ui.raw_video))
        self.det_thread.send_img.connect(lambda x: self.show_image(x, self.ui.out_video))
        self.det_thread.send_statistic.connect(self.show_statistic)
        self.det_thread.send_msg.connect(lambda x: self.show_msg(x))
        self.det_thread.send_percent.connect(lambda x: self.ui.progressBar.setValue(x))
        self.det_thread.send_fps.connect(lambda x: self.ui.fps_label.setText(x))

        self.ui.camerapushButton.clicked.connect(self.chose_cam)
        self.ui.rtsppushButton.clicked.connect(self.chose_rtsp)

        self.ui.runButton.clicked.connect(self.run_or_continue)
        self.ui.stopButton.clicked.connect(self.stop)

        self.ui.pushButton_fire.clicked.connect(self.find_fire)
        self.ui.pushButton_car.clicked.connect(self.find_car)
        self.ui.pushButton_exit.clicked.connect(self.close)

        self.ui.saveCheckBox.clicked.connect(self.is_save)
        self.load_setting()


    def is_save(self):
        if self.ui.saveCheckBox.isChecked():
            self.det_thread.save_fold = './result'
        else:
            self.det_thread.save_fold = None

    def chose_rtsp(self):
        self.rtsp_window = Window()
        config_file = 'config/ip.json'
        if not os.path.exists(config_file):
            ip = "rtsp://admin:admin888@192.168.1.67:555"
            new_config = {"ip": ip}
            new_json = json.dumps(new_config, ensure_ascii=False, indent=2)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(new_json)
        else:
            config = json.load(open(config_file, 'r', encoding='utf-8'))
            ip = config['ip']
        self.rtsp_window.rtspEdit.setText(ip)
        self.rtsp_window.show()
        self.rtsp_window.rtspButton.clicked.connect(lambda: self.load_rtsp(self.rtsp_window.rtspEdit.text()))

    def load_rtsp(self, ip):
        try:
            self.stop()
            MessageBox(
                self.ui.closeButton, title='Tips', text='Loading rtsp stream', time=1000, auto=True).exec_()
            self.det_thread.source = ip
            new_config = {"ip": ip}
            new_json = json.dumps(new_config, ensure_ascii=False, indent=2)
            with open('config/ip.json', 'w', encoding='utf-8') as f:
                f.write(new_json)
            self.statistic_msg('Loading rtsp：{}'.format(ip))
            self.rtsp_window.close()
        except Exception as e:
            self.statistic_msg('%s' % e)

    def chose_cam(self):
        try:
            self.stop()
            MessageBox(
                self.ui.closeButton, title='Tips', text='Loading camera', time=2000, auto=True).exec_()
            # get the number of local cameras
            _, cams = Camera().get_cam_num()
            popMenu = QMenu()
            popMenu.setFixedWidth(self.ui.camerapushButton.width())
            popMenu.setStyleSheet('''
                                            QMenu {
                                            font-size: 16px;
                                            font-family: "Microsoft YaHei UI";
                                            font-weight: light;
                                            color:white;
                                            padding-left: 5px;
                                            padding-right: 5px;
                                            padding-top: 4px;
                                            padding-bottom: 4px;
                                            border-style: solid;
                                            border-width: 0px;
                                            border-color: rgba(255, 255, 255, 255);
                                            border-radius: 3px;
                                            background-color: rgba(200, 200, 200,50);}
                                            ''')

            for cam in cams:
                exec("action_%s = QAction('%s')" % (cam, cam))
                exec("popMenu.addAction(action_%s)" % cam)

            x = self.ui.camerapushButton.mapToGlobal(self.ui.camerapushButton.pos()).x()
            y = self.ui.camerapushButton.mapToGlobal(self.ui.camerapushButton.pos()).y()
            y = y + self.ui.camerapushButton.frameGeometry().height()
            pos = QPoint(x, y)
            action = popMenu.exec_(pos)
            if action:
                self.det_thread.source = action.text()
                self.statistic_msg('Loading camera：{}'.format(action.text()))
        except Exception as e:
            self.statistic_msg('%s' % e)

    def load_setting(self):
        config_file = 'config/setting.json'
        if not os.path.exists(config_file):
            iou = 0.26
            conf = 0.33
            rate = 10
            check = 0
            savecheck = 0
            new_config = {"iou": iou,
                          "conf": conf,
                          "rate": rate,
                          "check": check,
                          "savecheck": savecheck
                          }
            new_json = json.dumps(new_config, ensure_ascii=False, indent=2)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(new_json)
        else:
            config = json.load(open(config_file, 'r', encoding='utf-8'))
            if len(config) != 5:
                check = 0
                savecheck = 0
            else:
                check = config['check']
                savecheck = config['savecheck']
        self.det_thread.rate_check = check
        self.ui.saveCheckBox.setCheckState(savecheck)
        self.is_save()

    def statistic_msg(self, msg):
        self.ui.statistic_label.setText(msg)
        # self.qtimer.start(3000)

    def show_msg(self, msg):
        self.ui.runButton.setChecked(Qt.Unchecked)
        self.statistic_msg(msg)
        if msg == "Finished":
            self.ui.saveCheckBox.setEnabled(True)

    def max_or_restore(self):
        if self.ui.maxButton.isChecked():
            self.showMaximized()
        else:
            self.showNormal()

    def run_or_continue(self):
        self.det_thread.jump_out = False
        if self.ui.runButton.isChecked():
            self.ui.saveCheckBox.setEnabled(False)
            self.det_thread.is_continue = True
            if not self.det_thread.isRunning():
                self.det_thread.start()
            source = os.path.basename(self.det_thread.source)
            source = 'camera' if source.isnumeric() else source
            self.statistic_msg('Detecting >> model：{}，file：{}'.
                               format(os.path.basename(self.det_thread.weights),
                                      source))
        else:
            self.det_thread.is_continue = False
            self.statistic_msg('Pause')

    def stop(self):
        self.det_thread.jump_out = True
        self.ui.saveCheckBox.setEnabled(True)

    def mousePressEvent(self, event):
        self.m_Position = event.pos()
        if event.button() == Qt.LeftButton:
            if 0 < self.m_Position.x() < self.ui.widget.pos().x() + self.ui.widget.width() and \
                    0 < self.m_Position.y() < self.ui.widget.pos().y() + self.ui.widget.height():
                self.m_flag = True

    def mouseMoveEvent(self, QMouseEvent):
        if Qt.LeftButton and self.m_flag:
            self.move(QMouseEvent.globalPos() - self.m_Position)

    def mouseReleaseEvent(self, QMouseEvent):
        self.m_flag = False

    @staticmethod
    def show_image(img_src, label):
        try:
            ih, iw, _ = img_src.shape
            w = label.geometry().width()
            h = label.geometry().height()
            # keep original aspect ratio
            if iw/w > ih/h:
                scal = w / iw
                nw = w
                nh = int(scal * ih)
                img_src_ = cv2.resize(img_src, (nw, nh))

            else:
                scal = h / ih
                nw = int(scal * iw)
                nh = h
                img_src_ = cv2.resize(img_src, (nw, nh))

            frame = cv2.cvtColor(img_src_, cv2.COLOR_BGR2RGB)
            img = QImage(frame.data, frame.shape[1], frame.shape[0], frame.shape[2] * frame.shape[1],
                         QImage.Format_RGB888)
            label.setPixmap(QPixmap.fromImage(img))

        except Exception as e:
            print(repr(e))

    def show_statistic(self, statistic_dic):
        try:
            statistic_dic = sorted(statistic_dic.items(), key=lambda x: x[1], reverse=True)
            statistic_dic = [i for i in statistic_dic if i[1] > 0]
            results = [' '+str(i[0]) + '：' + str(i[1]) for i in statistic_dic]

        except Exception as e:
            print(repr(e))
    def closeEvent(self, event):
        global user_now
        self.det_thread.jump_out = True
        config_file = 'config/setting.json'
        config = dict()
        config['iou'] = 0.26
        config['conf'] = 0.33
        config['rate'] = 10
        config['check'] = 0
        config['savecheck'] = self.ui.saveCheckBox.checkState()
        config_json = json.dumps(config, ensure_ascii=False, indent=2)
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write(config_json)
        MessageBox(
            self.ui.closeButton, title='Tips', text='Closing the program', time=2000, auto=True).exec_()
        self.close()

        if user_now in Managers:
            self.win = ManagerWindow()
        else :
            self.win = UserWindow()

    def find_car(self):
        pass
    #发现车祸，通知交警

    def find_fire(self):
        pass
    #发现火情通知火警


class Fire_Window(QMainWindow):
    def __init__(self):
        global user_now
        super().__init__()
        self.ui=Ui_MainWindow()
        self.ui.setupUi(self)
        self.m_flag = False
        self.show()
        # style 1: window can be stretched
        # self.setWindowFlags(Qt.CustomizeWindowHint | Qt.WindowStaysOnTopHint)

        # style 2: window can not be stretched
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint
                            | Qt.WindowSystemMenuHint | Qt.WindowMinimizeButtonHint | Qt.WindowMaximizeButtonHint)
        # self.setWindowOpacity(0.85)  # Transparency of window

        self.ui.minButton.clicked.connect(self.showMinimized)
        self.ui.maxButton.clicked.connect(self.max_or_restore)
        # show Maximized window
        self.ui.maxButton.animateClick(10)
        self.ui.closeButton.clicked.connect(self.close)

        self.qtimer = QTimer(self)
        self.qtimer.setSingleShot(True)
        self.qtimer.timeout.connect(lambda: self.ui.statistic_label.clear())

        # yolov5 thread
        self.det_thread = DetThread()
        self.model_type = "fire_YOLOv5s.pt"
        self.det_thread.weights = "./pt/%s" % self.model_type
        self.det_thread.source = '0'
        self.det_thread.percent_length = self.ui.progressBar.maximum()
        self.det_thread.send_raw.connect(lambda x: self.show_image(x, self.ui.raw_video))
        self.det_thread.send_img.connect(lambda x: self.show_image(x, self.ui.out_video))
        self.det_thread.send_statistic.connect(self.show_statistic)
        self.det_thread.send_msg.connect(lambda x: self.show_msg(x))
        self.det_thread.send_percent.connect(lambda x: self.ui.progressBar.setValue(x))
        self.det_thread.send_fps.connect(lambda x: self.ui.fps_label.setText(x))

        self.ui.camerapushButton.clicked.connect(self.chose_cam)
        self.ui.rtsppushButton.clicked.connect(self.chose_rtsp)

        self.ui.runButton.clicked.connect(self.run_or_continue)
        self.ui.stopButton.clicked.connect(self.stop)

        self.ui.pushButton_fire.clicked.connect(self.find_fire)
        self.ui.pushButton_location.clicked.connect(self.location)
        self.ui.pushButton_exit.clicked.connect(self.close)

        self.ui.saveCheckBox.clicked.connect(self.is_save)
        self.load_setting()


    def is_save(self):
        if self.ui.saveCheckBox.isChecked():
            self.det_thread.save_fold = './result'
        else:
            self.det_thread.save_fold = None

    def chose_rtsp(self):
        self.rtsp_window = Window()
        config_file = 'config/ip.json'
        if not os.path.exists(config_file):
            ip = "rtsp://admin:admin888@192.168.1.67:555"
            new_config = {"ip": ip}
            new_json = json.dumps(new_config, ensure_ascii=False, indent=2)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(new_json)
        else:
            config = json.load(open(config_file, 'r', encoding='utf-8'))
            ip = config['ip']
        self.rtsp_window.rtspEdit.setText(ip)
        self.rtsp_window.show()
        self.rtsp_window.rtspButton.clicked.connect(lambda: self.load_rtsp(self.rtsp_window.rtspEdit.text()))

    def load_rtsp(self, ip):
        try:
            self.stop()
            MessageBox(
                self.ui.closeButton, title='Tips', text='Loading rtsp stream', time=1000, auto=True).exec_()
            self.det_thread.source = ip
            new_config = {"ip": ip}
            new_json = json.dumps(new_config, ensure_ascii=False, indent=2)
            with open('config/ip.json', 'w', encoding='utf-8') as f:
                f.write(new_json)
            self.statistic_msg('Loading rtsp：{}'.format(ip))
            self.rtsp_window.close()
        except Exception as e:
            self.statistic_msg('%s' % e)

    def chose_cam(self):
        try:
            self.stop()
            MessageBox(
                self.ui.closeButton, title='Tips', text='Loading camera', time=2000, auto=True).exec_()
            # get the number of local cameras
            _, cams = Camera().get_cam_num()
            popMenu = QMenu()
            popMenu.setFixedWidth(self.ui.camerapushButton.width())
            popMenu.setStyleSheet('''
                                            QMenu {
                                            font-size: 16px;
                                            font-family: "Microsoft YaHei UI";
                                            font-weight: light;
                                            color:white;
                                            padding-left: 5px;
                                            padding-right: 5px;
                                            padding-top: 4px;
                                            padding-bottom: 4px;
                                            border-style: solid;
                                            border-width: 0px;
                                            border-color: rgba(255, 255, 255, 255);
                                            border-radius: 3px;
                                            background-color: rgba(200, 200, 200,50);}
                                            ''')

            for cam in cams:
                exec("action_%s = QAction('%s')" % (cam, cam))
                exec("popMenu.addAction(action_%s)" % cam)

            x = self.ui.camerapushButton.mapToGlobal(self.ui.camerapushButton.pos()).x()
            y = self.ui.camerapushButton.mapToGlobal(self.ui.camerapushButton.pos()).y()
            y = y + self.ui.camerapushButton.frameGeometry().height()
            pos = QPoint(x, y)
            action = popMenu.exec_(pos)
            if action:
                self.det_thread.source = action.text()
                self.statistic_msg('Loading camera：{}'.format(action.text()))
        except Exception as e:
            self.statistic_msg('%s' % e)

    def load_setting(self):
        config_file = 'config/setting.json'
        if not os.path.exists(config_file):
            iou = 0.26
            conf = 0.33
            rate = 10
            check = 0
            savecheck = 0
            new_config = {"iou": iou,
                          "conf": conf,
                          "rate": rate,
                          "check": check,
                          "savecheck": savecheck
                          }
            new_json = json.dumps(new_config, ensure_ascii=False, indent=2)
            with open(config_file, 'w', encoding='utf-8') as f:
                f.write(new_json)
        else:
            config = json.load(open(config_file, 'r', encoding='utf-8'))
            if len(config) != 5:
                check = 0
                savecheck = 0
            else:
                check = config['check']
                savecheck = config['savecheck']
        self.det_thread.rate_check = check
        self.ui.saveCheckBox.setCheckState(savecheck)
        self.is_save()

    def statistic_msg(self, msg):
        self.ui.statistic_label.setText(msg)
        # self.qtimer.start(3000)

    def show_msg(self, msg):
        self.ui.runButton.setChecked(Qt.Unchecked)
        self.statistic_msg(msg)
        if msg == "Finished":
            self.ui.saveCheckBox.setEnabled(True)

    def max_or_restore(self):
        if self.ui.maxButton.isChecked():
            self.showMaximized()
        else:
            self.showNormal()

    def run_or_continue(self):
        self.det_thread.jump_out = False
        if self.ui.runButton.isChecked():
            self.ui.saveCheckBox.setEnabled(False)
            self.det_thread.is_continue = True
            if not self.det_thread.isRunning():
                self.det_thread.start()
            source = os.path.basename(self.det_thread.source)
            source = 'camera' if source.isnumeric() else source
            self.statistic_msg('Detecting >> model：{}，file：{}'.
                               format(os.path.basename(self.det_thread.weights),
                                      source))
        else:
            self.det_thread.is_continue = False
            self.statistic_msg('Pause')

    def stop(self):
        self.det_thread.jump_out = True
        self.ui.saveCheckBox.setEnabled(True)

    def mousePressEvent(self, event):
        self.m_Position = event.pos()
        if event.button() == Qt.LeftButton:
            if 0 < self.m_Position.x() < self.ui.widget.pos().x() + self.ui.widget.width() and \
                    0 < self.m_Position.y() < self.ui.widget.pos().y() + self.ui.widget.height():
                self.m_flag = True

    def mouseMoveEvent(self, QMouseEvent):
        if Qt.LeftButton and self.m_flag:
            self.move(QMouseEvent.globalPos() - self.m_Position)

    def mouseReleaseEvent(self, QMouseEvent):
        self.m_flag = False

    @staticmethod
    def show_image(img_src, label):
        try:
            ih, iw, _ = img_src.shape
            w = label.geometry().width()
            h = label.geometry().height()
            # keep original aspect ratio
            if iw/w > ih/h:
                scal = w / iw
                nw = w
                nh = int(scal * ih)
                img_src_ = cv2.resize(img_src, (nw, nh))

            else:
                scal = h / ih
                nw = int(scal * iw)
                nh = h
                img_src_ = cv2.resize(img_src, (nw, nh))

            frame = cv2.cvtColor(img_src_, cv2.COLOR_BGR2RGB)
            img = QImage(frame.data, frame.shape[1], frame.shape[0], frame.shape[2] * frame.shape[1],
                         QImage.Format_RGB888)
            label.setPixmap(QPixmap.fromImage(img))

        except Exception as e:
            print(repr(e))

    def show_statistic(self, statistic_dic):
        try:
            statistic_dic = sorted(statistic_dic.items(), key=lambda x: x[1], reverse=True)
            statistic_dic = [i for i in statistic_dic if i[1] > 0]
            results = [' '+str(i[0]) + '：' + str(i[1]) for i in statistic_dic]

        except Exception as e:
            print(repr(e))
    def closeEvent(self, event):
        global user_now
        self.det_thread.jump_out = True
        config_file = 'config/setting.json'
        config = dict()
        config['iou'] = 0.26
        config['conf'] = 0.33
        config['rate'] = 10
        config['check'] = 0
        config['savecheck'] = self.ui.saveCheckBox.checkState()
        config_json = json.dumps(config, ensure_ascii=False, indent=2)
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write(config_json)
        MessageBox(
            self.ui.closeButton, title='Tips', text='Closing the program', time=2000, auto=True).exec_()
        self.close()
        if user_now in Managers:
            self.win = ManagerWindow()
        else :
            self.win = UserWindow()



    def location(self):
        pass
    #发送当前坐标函数

    def find_fire(self):
        pass
    #发现火情通知火警

class LoginWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_Login()
        self.ui.setupUi(self)
        self.m_flag= False
        self.setWindowFlag(QtCore.Qt.FramelessWindowHint)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.show()
        self.ui.pushButton_Login.clicked.connect(lambda :self.flash())
        self.ui.pushButton_Login.clicked.connect(lambda: self.ui.stackedWidget.setCurrentIndex(0))
        self.ui.pushButton_Register.clicked.connect(lambda :self.flash())
        self.ui.pushButton_Register.clicked.connect(lambda: self.ui.stackedWidget.setCurrentIndex(1))
        self.ui.pushButton_LFinsh.clicked.connect(lambda :self.login_in())
        self.ui.pushButton_Login.clicked.connect(lambda :self.ui.stackedWidget_2.setCurrentIndex(0))
        self.ui.pushButton_RFinsh.clicked.connect(lambda :self.Register())
        self.ui.pushButton_Register.clicked.connect(lambda :self.ui.stackedWidget_2.setCurrentIndex(0))


    def flash(self):
        self.ui.lineEdit_RPA.setText('')
        self.ui.lineEdit_RZH.setText('')
        self.ui.lineEdit_LPA.setText('')
        self.ui.lineEdit_LZH.setText('')
        self.ui.lineEdit_RSurePA.setText('')
        self.ui.stackedWidget_2.setCurrentIndex(0)


    def login_in(self):
        global Managers
        global Users
        global user_now
        account = self.ui.lineEdit_LZH.text()
        password = self.ui.lineEdit_LPA.text()
        conn = psycopg2.connect(
            database='UserData',
            user='postgres',
            password='2909803712',
            host='127.0.0.1',
            port='5432')
        cur = conn.cursor()
        cur.execute("select * from users")
        conn.commit()
        rows = cur.fetchall()
        for row in rows:
            Users[row[0]]=row[1]
        conn.close()
        conn = psycopg2.connect(
            database='ManagerData',
            user='postgres',
            password='2909803712',
            host='127.0.0.1',
            port='5432')
        cur = conn.cursor()
        cur.execute("select * from users")
        conn.commit()
        rows = cur.fetchall()
        for row in rows:
            Managers[row[0]] = row[1]
        conn.close()
        if account in Managers and password ==Managers[account] :
            user_now=account
            self.win = ManagerWindow()
            self.close()
        elif account in Users and password == Users[account] :
            user_now=account
            self.win = UserWindow()
            self.close()
        elif len(account) == 0 or len(password) == 0:
            self.ui.stackedWidget_2.setCurrentIndex(6)
        elif account not in Managers and account not in Users:
            self.ui.stackedWidget_2.setCurrentIndex(2)
        elif account in Managers and password !=Managers[account] or account in Users and password !=Users[account]:
            self.ui.stackedWidget_2.setCurrentIndex(1)



    def Register(self):
        global Managers
        global Users
        account = self.ui.lineEdit_RZH.text()
        password = self.ui.lineEdit_RPA.text()
        sure_password = self.ui.lineEdit_RSurePA.text()
        conn = psycopg2.connect(
            database='UserData',
            user='postgres',
            password='2909803712',
            host='127.0.0.1',
            port='5432')
        cur = conn.cursor()
        cur.execute("select * from users")
        conn.commit()
        rows = cur.fetchall()
        for row in rows:
            Users[row[0]] = row[1]
        conn.close()
        conn = psycopg2.connect(
            database='ManagerData',
            user='postgres',
            password='2909803712',
            host='127.0.0.1',
            port='5432')
        cur = conn.cursor()
        cur.execute("select * from users")
        conn.commit()
        rows = cur.fetchall()
        for row in rows:
            Managers[row[0]] = row[1]
        conn.close()
        if len(account)==0 or len(password) ==0 or len(sure_password) ==0:
            self.ui.stackedWidget_2.setCurrentIndex(6)
        elif account in Managers or account in Users:
            self.ui.stackedWidget_2.setCurrentIndex(3)
        elif password != sure_password:
            self.ui.stackedWidget_2.setCurrentIndex(4)
        else:
            conn = psycopg2.connect(
                database='UserData',
                user='postgres',
                password='2909803712',
                host='127.0.0.1',
                port='5432')
            cur = conn.cursor()
            cur.execute(f"insert into users values('{account}','{password}')")
            conn.commit()
            conn.close()
            Users[account]=password
            self.ui.stackedWidget_2.setCurrentIndex(5)


    # 使界面可拖动
    def mousePressEvent(self, event):
        self.m_Position = event.pos()
        if event.button() == Qt.LeftButton:
            if 0 < self.m_Position.x() < self.ui.frame_3.pos().x() + self.ui.frame_3.width() and \
                    0 < self.m_Position.y() < self.ui.frame_3.pos().y() + self.ui.frame_3.height():
                self.m_flag = True

    def mouseMoveEvent(self, QMouseEvent):
        if Qt.LeftButton and self.m_flag:
            self.move(QMouseEvent.globalPos() - self.m_Position)

    def mouseReleaseEvent(self, QMouseEvent):
        self.m_flag = False


class ManagerWindow(QMainWindow):
    def __init__(self):
        global user_now
        super().__init__()
        self.ui = Ui_ManagerWindow()
        self.ui.setupUi(self)
        self.m_flag=False
        self.setWindowFlag(QtCore.Qt.FramelessWindowHint)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.show()
        self.ui.label.setText(user_now+',你好')
        self.ui.stackedWidget.setCurrentIndex(0)
        self.ui.pushButton_ManagerZH.clicked.connect(lambda: self.accountFlash())
        self.ui.pushButton_ManagerZH.clicked.connect(lambda :self.ui.stackedWidget.setCurrentIndex(1))
        self.ui.pushButton_loginout.clicked.connect(lambda: self.Goout())
        self.ui.pushButton_9.clicked.connect(lambda :self.ChangePassword())
        self.ui.pushButton_ManagerIUser.clicked.connect(lambda :self.UserControl())
        self.ui.pushButton_ChangePassword.clicked.connect(lambda :self.ui.stackedWidget_2.setCurrentIndex(0))
        self.ui.pushButton_ChangePassword.clicked.connect(lambda :self.accountFlash())
        self.ui.pushButton_Changeaccount.clicked.connect(lambda :self.ui.stackedWidget_2.setCurrentIndex(1))
        self.ui.pushButton_Changeaccount.clicked.connect(lambda :self.accountFlash())
        self.ui.pushButton_addManager.clicked.connect(lambda :self.ui.stackedWidget_2.setCurrentIndex(2))
        self.ui.pushButton_addManager.clicked.connect(lambda :self.accountFlash())
        self.ui.pushButton_sure_account.clicked.connect(lambda :self.Changeaccount())
        self.ui.pushButton_sure_add.clicked.connect(lambda :self.addManager())
        self.ui.pushButton_to_car.clicked.connect(lambda : self.GoCar())
        self.ui.pushButton_to_fire.clicked.connect(lambda :self.GoFire())
        self.ui.pushButton_to_history.clicked.connect(lambda :self.GoHistory())


    def GoHistory(self):
        self.ui.tableWidget_3.setRowCount(2)
        valueitem = QtWidgets.QTableWidgetItem(f"{'车祸'}")
        self.ui.tableWidget_3.setItem(0,0,valueitem)
        valueitem = QtWidgets.QTableWidgetItem(f"{'12:00'}")
        self.ui.tableWidget_3.setItem(0,1,valueitem)
        valueitem = QtWidgets.QTableWidgetItem(f"{'鼎新大道'}")
        self.ui.tableWidget_3.setItem(0,2,valueitem)
        valueitem = QtWidgets.QTableWidgetItem(f"{'火情'}")
        self.ui.tableWidget_3.setItem(1,0,valueitem)
        valueitem = QtWidgets.QTableWidgetItem(f"{'13:00'}")
        self.ui.tableWidget_3.setItem(1,1,valueitem)
        valueitem = QtWidgets.QTableWidgetItem(f"{'鼎山大道'}")
        self.ui.tableWidget_3.setItem(1,2,valueitem)
        self.ui.stackedWidget.setCurrentIndex(3)
    def GoCar(self):
        self.close()
        self.win=Window_car()

    def GoFire(self):
        self.close()
        self.win=Fire_Window()


    def accountFlash(self):
        self.ui.lineEdit_Moldpassword.setText('')
        self.ui.lineEdit_Mnewpassword.setText('')
        self.ui.lineEdit_Msurepassword.setText('')
        self.ui.stackedWidget_3.setCurrentIndex(0)
        self.ui.lineEdit_New_account.setText('')
        self.ui.stackedWidget_4.setCurrentIndex(0)
        self.ui.lineEdit_account.setText('')
        self.ui.lineEdit_add_password.setText('')
        self.ui.lineEdit_add_surepassword.setText('')
        self.ui.stackedWidget_5.setCurrentIndex(0)



    def addManager(self):
        global Managers
        global Users
        account = self.ui.lineEdit_account.text()
        password = self.ui.lineEdit_add_password.text()
        sure_password = self.ui.lineEdit_add_surepassword.text()
        if len(account) == 0 or len(password) == 0 or len(sure_password) == 0:
            self.ui.stackedWidget_5.setCurrentIndex(2)
        elif account in Managers or account in Users:
            self.ui.stackedWidget_5.setCurrentIndex(1)
        elif password != sure_password:
            self.ui.stackedWidget_5.setCurrentIndex(3)
        else:
            conn = psycopg2.connect(
                database='ManagerData',
                user='postgres',
                password='2909803712',
                host='127.0.0.1',
                port='5432')
            cur = conn.cursor()
            cur.execute(f"insert into users values('{account}','{password}')")
            conn.commit()
            conn.close()
            Managers[account]=password
            self.ui.stackedWidget_5.setCurrentIndex(4)




    def Changeaccount(self):
        global user_now
        new_account=self.ui.lineEdit_New_account.text()
        if len(new_account) == 0:
            self.ui.stackedWidget_4.setCurrentIndex(2)
        else:
            conn = psycopg2.connect(
                database='ManagerData',
                user='postgres',
                password='2909803712',
                host='127.0.0.1',
                port='5432')
            cur = conn.cursor()
            cur.execute(f"update users set accounts='{new_account}' where accounts='{user_now}'")
            conn.commit()
            conn.close()
            Managers[new_account]=Managers.pop(user_now)
            user_now=new_account
            self.ui.label.setText(user_now+',你好')
            self.ui.stackedWidget_4.setCurrentIndex(1)

    def UserControl(self):
        Managerscount =len(Managers)
        Userscount =len(Users)
        self.ui.tableWidget.setRowCount(Managerscount)
        self.ui.tableWidget_2.setRowCount(Userscount)
        i=0
        self.button_Change=[]
        self.button_Delete=[]

        for key,value in Managers.items():
            keyitem=QtWidgets.QTableWidgetItem(f"{key}")
            keyitem.setFlags(QtCore.Qt.ItemFlag(0))
            keyitem.setFlags(QtCore.Qt.ItemIsEnabled)
            valueitem=QtWidgets.QTableWidgetItem(f"{value}")
            self.ui.tableWidget.setItem(i,0,keyitem)
            self.ui.tableWidget.setItem(i,1,valueitem)
            self.button_Change.append(i)
            self.button_Delete.append(i)
            self.button_Change[i] = QtWidgets.QPushButton(self)
            self.button_Delete[i]=QtWidgets.QPushButton(self)
            self.button_Change[i].setText("修改")
            self.button_Delete[i].setText("删除")
            self.button_Change[i].setStyleSheet(''' text-align : center;
                                  background-color : rgb(52, 255, 76);
                                  height : 30px;
                                  border-style: outset;
                                  font : 13px; 
                                  border-radius:5px;
                                  ''')
            self.button_Delete[i].setStyleSheet(''' text-align : center;
                                  background-color : rgb(255, 75, 78);
                                  height : 30px;
                                  border-style: outset;
                                  font : 13px; 
                                  border-radius:5px;
                                  ''')
            self.button_Change[i].setFixedSize(100,30)
            self.button_Delete[i].setFixedSize(100,30)
            widget = QWidget()
            hLayout = QHBoxLayout()
            hLayout.addWidget(self.button_Change[i])
            hLayout.addWidget(self.button_Delete[i])
            # 设置水平居中
            hLayout.setAlignment(Qt.AlignCenter)
            # 设置部件周围的左、上、右、下边距
            hLayout.setContentsMargins(10, 0, 10, 0)
            # 添加布局
            widget.setLayout(hLayout)
            self.button_Change[i].clicked.connect(lambda :self.ChangeInformation('ManagerData'))
            self.button_Delete[i].clicked.connect(lambda :self.DeleteInformation('ManagerData'))
            self.ui.tableWidget.setCellWidget(i,2,widget)
            i=i+1

            self.Userbutton_Change = []
            self.Userbutton_Delete = []
            j=0
            for key, value in Users.items():
                key_item = QtWidgets.QTableWidgetItem(f"{key}")
                key_item.setFlags(QtCore.Qt.ItemFlag(0))
                key_item.setFlags(QtCore.Qt.ItemIsEnabled)
                value_item = QtWidgets.QTableWidgetItem(f"{value}")
                self.ui.tableWidget_2.setItem(j, 0, key_item)
                self.ui.tableWidget_2.setItem(j, 1, value_item)
                self.Userbutton_Change.append(j)
                self.Userbutton_Delete.append(j)
                self.Userbutton_Change[j] = QtWidgets.QPushButton(self)
                self.Userbutton_Delete[j] = QtWidgets.QPushButton(self)
                self.Userbutton_Change[j].setText("修改")
                self.Userbutton_Delete[j].setText("删除")
                self.Userbutton_Change[j].setStyleSheet(''' text-align : center;
                                              background-color : rgb(52, 255, 76);
                                              height : 30px;
                                              border-style: outset;
                                              font : 13px; 
                                              border-radius:5px;
                                              ''')
                self.Userbutton_Delete[j].setStyleSheet(''' text-align : center;
                                              background-color : rgb(255, 75, 78);
                                              height : 30px;
                                              border-style: outset;
                                              font : 13px; 
                                              border-radius:5px;
                                              ''')
                self.Userbutton_Change[j].setFixedSize(100, 30)
                self.Userbutton_Delete[j].setFixedSize(100, 30)
                widget_2 = QWidget()
                hLayout_2 = QHBoxLayout()
                hLayout_2.addWidget(self.Userbutton_Change[j])
                hLayout_2.addWidget(self.Userbutton_Delete[j])
                # 设置水平居中
                hLayout_2.setAlignment(Qt.AlignCenter)
                # 设置部件周围的左、上、右、下边距
                hLayout_2.setContentsMargins(10, 0, 10, 0)
                # 添加布局
                widget_2.setLayout(hLayout_2)
                self.Userbutton_Change[j].clicked.connect(lambda: self.ChangeInformation('UserData'))
                self.Userbutton_Delete[j].clicked.connect(lambda: self.DeleteInformation('UserData'))
                self.ui.tableWidget_2.setCellWidget(j, 2, widget_2)
                j = j + 1
        self.ui.stackedWidget.setCurrentIndex(2)


    def DeleteInformation(self,path):
        button = self.sender()
        if button:
            # 确定位置的时候这里是关键
             row = self.ui.tableWidget.indexAt(button.parent().pos()).row()

        if path == 'ManagerData':
            account = self.ui.tableWidget.item(row, 0).text()
            del Managers[account]
        else:
            account = self.ui.tableWidget_2.item(row, 0).text()
            del Users[account]
        conn = psycopg2.connect(
            database=path,
            user='postgres',
            password='2909803712',
            host='127.0.0.1',
            port='5432')
        cur = conn.cursor()
        cur.execute(f"delete from users where accounts='{account}'")
        conn.commit()
        conn.close()
        self.UserControl()



    def ChangeInformation(self,path):
        button = self.sender()
        if button:
            # 确定位置的时候这里是关键
            row = self.ui.tableWidget.indexAt(button.parent().pos()).row()

        if path == 'ManagerData':
            new_password = self.ui.tableWidget.item(row, 1).text()
            account = self.ui.tableWidget.item(row, 0).text()
            Managers[account]=new_password
        else:
            new_password = self.ui.tableWidget_2.item(row, 1).text()
            account = self.ui.tableWidget_2.item(row, 0).text()
            Users[account]=new_password
        conn = psycopg2.connect(
            database=path,
            user='postgres',
            password='2909803712',
            host='127.0.0.1',
            port='5432')
        cur = conn.cursor()
        cur.execute(f"update users set passwords='{new_password}' where accounts='{account}'")
        conn.commit()
        conn.close()
        self.UserControl()


    def ChangePassword(self):
        global user_now
        global Managers
        new_Passord= self.ui.lineEdit_Mnewpassword.text()
        old_Password= self.ui.lineEdit_Moldpassword.text()
        sure_Password= self.ui.lineEdit_Msurepassword.text()
        if old_Password == Managers[user_now] :
            if new_Passord == sure_Password:
                conn = psycopg2.connect(
                    database='ManagerData',
                    user='postgres',
                    password='2909803712',
                    host='127.0.0.1',
                    port='5432')
                cur = conn.cursor()
                cur.execute(f"update users set passwords ='{new_Passord}' where accounts ='{user_now}'")
                conn.commit()
                conn.close()
                Managers[user_now]=new_Passord
                self.ui.stackedWidget_3.setCurrentIndex(4)

            elif new_Passord!= sure_Password:
                self.ui.stackedWidget_3.setCurrentIndex(3)


        elif len(old_Password) == 0 or len(new_Passord) == 0 or len(sure_Password) == 0:
            self.ui.stackedWidget_3.setCurrentIndex(2)

        else:
            self.ui.stackedWidget_3.setCurrentIndex(1)


    def Goout(self):
        global user_now
        self.close()
        self.win = LoginWindow()
        user_now = ''
        Managers.clear()
        Users.clear()

    # 使界面可拖动
    def mousePressEvent(self, event):
        self.m_Position = event.pos()
        if event.button() == Qt.LeftButton:
            if 0 < self.m_Position.x() < self.ui.frame.pos().x() + self.ui.frame.width() and \
                    0 < self.m_Position.y() < self.ui.frame.pos().y() + self.ui.frame.height():
                self.m_flag = True

    def mouseMoveEvent(self, QMouseEvent):
        if Qt.LeftButton and self.m_flag:
            self.move(QMouseEvent.globalPos() - self.m_Position)

    def mouseReleaseEvent(self, QMouseEvent):
        self.m_flag = False

class UserWindow(QMainWindow):
    def __init__(self):

        global user_now
        super().__init__()
        self.ui = Ui_UserWindow()
        self.ui.setupUi(self)
        self.m_flag=False
        self.setWindowFlag(QtCore.Qt.FramelessWindowHint)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.show()
        self.ui.stackedWidget.setCurrentIndex(0)
        self.ui.label.setText(user_now+',你好')
        self.ui.pushButton_ManagerZH.clicked.connect(lambda: self.accountFlash())
        self.ui.pushButton_ManagerZH.clicked.connect(lambda :self.ui.stackedWidget.setCurrentIndex(1))
        self.ui.pushButton_loginout.clicked.connect(lambda: self.Goout())
        self.ui.pushButton_9.clicked.connect(lambda :self.ChangePassword())
        self.ui.pushButton_ChangePassword.clicked.connect(lambda :self.ui.stackedWidget_2.setCurrentIndex(0))
        self.ui.pushButton_ChangePassword.clicked.connect(lambda :self.accountFlash())
        self.ui.pushButton_Changeaccount.clicked.connect(lambda :self.ui.stackedWidget_2.setCurrentIndex(1))
        self.ui.pushButton_Changeaccount.clicked.connect(lambda :self.accountFlash())
        self.ui.pushButton_sure_account.clicked.connect(lambda :self.Changeaccount())
        self.ui.pushButton_to_car.clicked.connect(lambda: self.GoCar())
        self.ui.pushButton_to_fire.clicked.connect(lambda: self.GoFire())
        self.ui.pushButton_to_history.clicked.connect(lambda: self.GoHistory())

    def GoHistory(self):
        self.ui.tableWidget_3.setRowCount(2)
        valueitem = QtWidgets.QTableWidgetItem(f"{'车祸'}")
        self.ui.tableWidget_3.setItem(0, 0, valueitem)
        valueitem = QtWidgets.QTableWidgetItem(f"{'12:00'}")
        self.ui.tableWidget_3.setItem(0, 1, valueitem)
        valueitem = QtWidgets.QTableWidgetItem(f"{'鼎新大道'}")
        self.ui.tableWidget_3.setItem(0, 2, valueitem)
        valueitem = QtWidgets.QTableWidgetItem(f"{'火情'}")
        self.ui.tableWidget_3.setItem(1, 0, valueitem)
        valueitem = QtWidgets.QTableWidgetItem(f"{'13:00'}")
        self.ui.tableWidget_3.setItem(1, 1, valueitem)
        valueitem = QtWidgets.QTableWidgetItem(f"{'鼎山大道'}")
        self.ui.tableWidget_3.setItem(1, 2, valueitem)
        self.ui.stackedWidget.setCurrentIndex(2)


    def GoCar(self):
        self.close()
        self.win = Window_car()

    def GoFire(self):
        self.close()
        self.win = Fire_Window()

    def accountFlash(self):
        self.ui.lineEdit_Moldpassword.setText('')
        self.ui.lineEdit_Mnewpassword.setText('')
        self.ui.lineEdit_Msurepassword.setText('')
        self.ui.stackedWidget_3.setCurrentIndex(0)
        self.ui.lineEdit_New_account.setText('')
        self.ui.stackedWidget_4.setCurrentIndex(0)



    def ChangePassword(self):
        global user_now
        global Users
        new_Passord = self.ui.lineEdit_Mnewpassword.text()
        old_Password = self.ui.lineEdit_Moldpassword.text()
        sure_Password = self.ui.lineEdit_Msurepassword.text()
        if old_Password == Managers[user_now]:
            if new_Passord == sure_Password:
                conn = psycopg2.connect(
                    database='UserData',
                    user='postgres',
                    password='2909803712',
                    host='127.0.0.1',
                    port='5432')
                cur = conn.cursor()
                cur.execute(f"update users set passwords ='{new_Passord}' where accounts ='{user_now}'")
                conn.commit()
                conn.close()
                Users[user_now] = new_Passord
                self.ui.stackedWidget_3.setCurrentIndex(4)

            elif new_Passord != sure_Password:
                self.ui.stackedWidget_3.setCurrentIndex(3)


        elif len(old_Password) == 0 or len(new_Passord) == 0 or len(sure_Password) == 0:
            self.ui.stackedWidget_3.setCurrentIndex(2)

        else:
            self.ui.stackedWidget_3.setCurrentIndex(1)


    def Changeaccount(self):
        global user_now
        new_account=self.ui.lineEdit_New_account.text()
        if len(new_account) == 0:
            self.ui.stackedWidget_4.setCurrentIndex(2)
        else:
            conn = psycopg2.connect(
                database='UserData',
                user='postgres',
                password='2909803712',
                host='127.0.0.1',
                port='5432')
            cur = conn.cursor()
            cur.execute(f"update users set accounts='{new_account}' where accounts='{user_now}'")
            conn.commit()
            conn.close()
            Users[new_account]=Users.pop(user_now)
            user_now=new_account
            self.ui.label.setText(user_now+',你好')
            self.ui.stackedWidget_4.setCurrentIndex(1)



    def Goout(self):
        global user_now
        self.close()
        self.win = LoginWindow()
        user_now = ''
        Managers.clear()
        Users.clear()

    # 使界面可拖动
    def mousePressEvent(self, event):
        self.m_Position = event.pos()
        if event.button() == Qt.LeftButton:
            if 0 < self.m_Position.x() < self.ui.frame.pos().x() + self.ui.frame.width() and \
                    0 < self.m_Position.y() < self.ui.frame.pos().y() + self.ui.frame.height():
                self.m_flag = True

    def mouseMoveEvent(self, QMouseEvent):
        if Qt.LeftButton and self.m_flag:
            self.move(QMouseEvent.globalPos() - self.m_Position)

    def mouseReleaseEvent(self, QMouseEvent):
        self.m_flag = False


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = LoginWindow()
    win.show()
    sys.exit(app.exec_())
