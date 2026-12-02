# RiftWeaver — Xé Vết Nứt Không Gian Bằng Cử Chỉ Tay

## 1. Ý tưởng
RiftWeaver là ứng dụng hiệu ứng AR tương tác không chạm trên webcam hoặc video (phục vụ livestream, quay clip sáng tạo nội dung và trình diễn thị giác 2D). Người dùng dùng cử chỉ tay để đặt điểm neo không gian, xé mở một vết nứt xoay và co giãn theo khoảng cách giữa hai bàn tay để nhìn xuyên sang "Tiên Cảnh" (hoặc "Vũ Trụ Hố Đen") với hiệu ứng thấu kính hấp dẫn, bão plasma và mảnh vỡ 3D, rồi nắm tay để đóng cổng.

- **Chỉ số mục tiêu trên dữ liệu chưa từng thấy (`test`):** `mAP50 ≥ 0.85`, `Recall ≥ 0.85` và `Precision ≥ 0.85` cho các cử chỉ điều khiển (`aim_pinch`, `tear_open`, `seal_fist`), tốc độ xử lý `≥ 20 FPS` trên GPU laptop phổ thông.

## 2. Dữ liệu (data card)
- **Nguồn & License:**
  - Phần tải về: tuyển chọn 3 lớp cử chỉ (`ok` → `aim_pinch`, `palm` → `tear_open`, `fist` → `seal_fist`) và mẫu âm (`no_gesture`) từ `schwein69/hagrid-subset` (nguồn gốc [HaGRID](https://github.com/hukenovs/hagrid), giấy phép **MIT License**).
  - Phần tự làm & xử lý: viết script `src/curate_hagrid.py` lọc ảnh theo 3 lớp bài toán, làm mờ tự động khuôn mặt bằng OpenCV Haar Cascade để đảm bảo riêng tư, dùng MediaPipe `HandLandmarker` tạo bounding box nháp cho bàn tay đang giơ cao, tự sinh thêm **36 ảnh ghép 2 tay cùng khung hình** (`synth_twohand_train`) từ các crop bàn tay trong tập `train`, và kiểm tra trực quan toàn bộ lưới nhãn `val`/`test` qua `runs/label-check/val_grid.jpg` và `runs/label-check/test_grid.jpg`.
- **Phân chia theo nguồn (chống rò rỉ dữ liệu):** Tôn trọng nguyên vẹn ranh giới `train / val / test` gốc của `hagrid-subset` (khác người chụp, khác phòng/nền, không chia ngẫu nhiên theo ảnh), kiểm tra trùng lặp nguồn bằng `src/prepare_split.py` (`docs/dataset-summary.txt`):
  - **Train (`hagrid_train` + `synth_twohand_train`):** 201 ảnh (15 ảnh âm tính, 70 box `aim_pinch`, 84 box `tear_open`, 68 box `seal_fist`).
  - **Val (`hagrid_val`):** 59 ảnh (5 ảnh âm tính, 18 box `aim_pinch`, 18 box `tear_open`, 18 box `seal_fist`).
  - **Test (`hagrid_test`):** 66 ảnh (6 ảnh âm tính, 20 box `aim_pinch`, 20 box `tear_open`, 20 box `seal_fist`).

## 3. Model và train
- **Bài toán & Mô hình:** Object Detection 3 lớp (`aim_pinch`, `tear_open`, `seal_fist`), fine-tune từ trọng số pretrained `yolo11n.pt` (2.59M tham số, 6.4 GFLOPs). Chọn `YOLO11n` vì kích thước checkpoint gọn (`5.24 MB`), tốc độ infer ~2.4–4.2 ms/ảnh trên GPU và dễ đạt real-time khi kết hợp với shader OpenCV.
- **Cấu hình & Môi trường train:** `imgsz=640`, `epochs=50`, `batch=16`, `seed=0`, chạy trên `NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)` trong ~3.5 phút.
- **Lưu trữ & Log:**
  - Trọng số chốt: `models/final.pt` (`5.24 MB`).
  - Log quá trình train: [docs/train-log.csv](docs/train-log.csv).

## 4. Đo trung thực
Ngưỡng confidence được quét và chốt **trên tập `val`** qua `src/eval_val.py` (`conf ∈ {0.25, 0.35, 0.45, 0.55, 0.65}`, xem [docs/val-threshold-sweep.txt](docs/val-threshold-sweep.txt)): chọn `conf = 0.55` vì đạt `F1 = 0.981` cao nhất trên `val` (`Precision = 1.000`, `Recall = 0.963`), lưu vào `models/conf.txt`. Sau đó mới chạy đo **1 lượt duy nhất** trên tập `test` (`66` ảnh, `60` nhãn thật + `6` ảnh âm tính) tại `IoU = 0.50`:

Kết quả test: mAP50 = 0.931, mAP50-95 = 0.789, Precision = 1.000, Recall = 0.933, F1 = 0.966

- Chi tiết log đo test (độ trễ trung bình `20.70 ms/frame`): [docs/test-metrics.txt](docs/test-metrics.txt).
  - `aim_pinch`: `TP=17, FP=0, FN=3` (`P=1.000, R=0.850, F1=0.919`)
  - `tear_open`: `TP=20, FP=0, FN=0` (`P=1.000, R=1.000, F1=1.000`)
  - `seal_fist`: `TP=19, FP=0, FN=1` (`P=1.000, R=0.950, F1=0.974`)

### Phân tích các ca lỗi thật trên tập `test` (tổng cộng 4/66 ảnh có lỗi)
1. **Bỏ sót `aim_pinch` ở góc chụp hất ngược sáng (`FN=1`):** Ở góc thấp ngoài trời nền trời gắt, bàn tay gần mép trên bị giảm tương phản nên điểm tin cậy rơi dưới ngưỡng `0.55`.
   ![Lỗi 1: góc thấp ngược sáng](docs/errors/error_01_hagrid_test__hagrid_test_0009.jpg)
2. **Bỏ sót `aim_pinch` trong phòng tối nhiễu hạt (`FN=1`):** Ánh sáng yếu và nhiễu cảm biến làm đường nét các ngón tay chụm bị mờ nhòe, model không đủ tự tin để vượt ngưỡng `0.55`.
   ![Lỗi 2: phòng tối nhiễu hạt](docs/errors/error_02_hagrid_test__hagrid_test_0016.jpg)
3. **Bỏ sót `aim_pinch` khi đứng quá xa camera (`FN=1`):** Bàn tay chỉ chiếm ~4% chiều rộng khung hình trước nền tủ điện nhiều chi tiết vuông vức gây nhiễu.
   ![Lỗi 3: bàn tay quá nhỏ ở xa](docs/errors/error_03_hagrid_test__hagrid_test_0018.jpg)
4. **Cháy sáng cục bộ + sai sót nhãn nháp auto-label (`FN=1`):** Nắm đấm tay phải giơ lên bị lóa nắng gắt khiến MediaPipe lúc auto-label bỏ sót và gán nhầm nhãn cho bàn tay trái đang buông thõng; model đã không nhận nhầm tay buông thõng nhưng vẫn bỏ sót nắm đấm bị lóa sáng.
   ![Lỗi 4: lóa sáng và nhiễu nhãn nháp](docs/errors/error_04_hagrid_test__hagrid_test_0053.jpg)

## 5. App
`RiftWeaver` xử lý đầu ra detection theo 3 tầng (`src/rift_logic.py` → `src/world_gen.py` → `src/rift_vfx.py` → `src/app.py`):
- **Máy trạng thái & chống nhấp nháy (Hysteresis):** Chuyển đổi qua 4 trạng thái `IDLE` → `ANCHORING` → `RIFT_ACTIVE` → `SEALING` yêu cầu `N_open = 4` frame liên tiếp thấy `tear_open` để xé cổng và `N_close = 4` frame thấy `seal_fist` (hoặc `12` frame mất dấu) để đóng cổng.
- **Hình học 2 tay & làm mượt EMA:** Khi có 2 tay `tear_open`, app tính trung điểm $C$, khoảng cách mở $L$ và góc nghiêng $\theta = \text{atan2}(y_2 - y_1, x_2 - x_1)$ qua bộ lọc EMA (`alpha = 0.25`) kèm nội suy góc vòng $\pm\pi$; xuất số đo `Rift Area (%)` và góc xoay lên HUD.
- **Shader Xé Rách Hư Không & Thế giới song song:** Vẽ khe nứt đa giác góc cạnh 136 đỉnh với các nhánh sét phân nhánh, mây bão plasma FBM cuộn theo thời gian, mảnh vỡ không gian 3D xoay lộn, thấu kính hấp dẫn (`cv2.remap`) quanh viền ngoài và ghép cảnh parallax 2 thế giới (`celestial` Tiên Cảnh và `nebula` Hố Đen Interstellar, bấm `W` để chuyển).

Demo: docs/demo.gif

![Demo RiftWeaver chạy trên clip test](docs/demo.gif)

## 6. Thử nghiệm thêm (tuỳ chọn)
So sánh ảnh hưởng của kích thước ảnh đầu vào trên cùng tập `train`/`val` (`YOLO11n`, `device=0`, `seed=0`):
- **`imgsz = 320` (40 epochs, `runs/detect/rift_320`):** đạt `val mAP50 = 0.961`, `mAP50-95 = 0.724` (epoch 34–39), `Recall = 0.938`.
- **`imgsz = 640` (50 epochs, `runs/detect/rift_640`):** đạt `val mAP50 = 0.980`, `mAP50-95 = 0.819`, `Precision = 0.982`, `Recall = 0.970` (tăng `+0.095 mAP50-95`, đặc biệt cải thiện rõ khả năng định vị bàn tay ở xa). Chọn `imgsz = 640` làm `models/final.pt`.

## 7. Hạn chế và bước tiếp
- **Hạn chế ngoài thực tế:** Khi tay di chuyển quá nhanh gây nhòe chuyển động (motion blur), ngược sáng gắt, hoặc đứng quá xa webcam, `aim_pinch` dễ rớt dưới ngưỡng `0.55`. Ngoài ra, bước auto-label vẫn có thể sót nhãn ở ca lóa sáng (như ca lỗi #4) nếu không rà sửa thủ công 100% ảnh.
- **Nếu có thêm một tuần:** (1) Bổ sung dữ liệu quay trực tiếp từ webcam đa góc có motion blur và 2 tay thật thay cho ảnh ghép; (2) Dùng `YOLO11n-seg` hoặc segmentation tay nhẹ để tạo mặt nạ che khuất (occlusion) cho phép bàn tay nổi lên phía trước khe nứt không gian; (3) Chuyển phần shader FBM/lensing sang OpenGL/GLSL fragment shader để đạt ổn định `60 FPS` ở độ phân giải Full HD.

## 8. Cách chạy lại

### 1. Cài đặt môi trường (Windows PowerShell, tạo venv ngoài repo để tránh lỗi đường dẫn dài)
```powershell
$LabVenv = Join-Path $env:TEMP "ai20k-day18"
py -3.12 -m venv $LabVenv
$LabPy = Join-Path $LabVenv "Scripts\python.exe"
& $LabPy -m pip install --upgrade pip
& $LabPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
& $LabPy -m pip install -r requirements.txt
```

### 2. Tái tạo dữ liệu, train và đo lường
```powershell
# Tải và gán nhãn sơ bộ từ HaGRID + tạo cảnh 2 tay (hoặc tự quay bằng src/collect_data.py)
& $LabPy -B -m pip install mediapipe
& $LabPy -B src/curate_hagrid.py
& $LabPy -B src/prepare_split.py --train hagrid_train synth_twohand_train --val hagrid_val --test hagrid_test

# Train, quét ngưỡng val và đo 1 lần trên test
& $LabPy -B src/train.py --imgsz 640 --epochs 50 --batch 16 --export-final
& $LabPy -B src/eval_val.py
& $LabPy -B src/eval_test.py
```

### 3. Chạy app (`models/final.pt` và `models/conf.txt` đã có sẵn trong repo)
```powershell
# Chạy trên video mẫu có sẵn (không cần webcam)
& $LabPy -B src/app.py --source assets/sample_input.mp4

# Hoặc chạy trực tiếp với webcam (W: đổi Tiên Cảnh / Vũ Trụ | D: bật tắt box | Q: thoát)
& $LabPy -B src/app.py --source 0
```
