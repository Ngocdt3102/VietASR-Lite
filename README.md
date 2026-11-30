<div align="center">
  <h1>🎙️ VietASR-Lite</h1>
  <h3>Nhận dạng tiếng nói tiếng Việt tự động chuyển thành văn bản</h3>
  <p><em>Vietnamese Automatic Speech Recognition — Training from Scratch</em></p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python 3.11 hoặc 3.12 khuyến nghị" />
    <img src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch CPU" />
    <img src="https://img.shields.io/badge/Model-CNN%20%2B%20BiLSTM%20%2B%20CTC-087A74" alt="Kiến trúc mô hình" />
    <img src="https://img.shields.io/badge/Dataset-VIVOS-2563EB" alt="VIVOS" />
    <img src="https://img.shields.io/badge/Parameters-566%2C879-334155" alt="566879 tham số" />
  </p>
  <p>
    <a href="#bat-dau">🚀 Cài đặt</a> ·
    <a href="#huan-luyen">🧠 Huấn luyện</a> ·
    <a href="#ung-dung">🖥️ Chạy ứng dụng</a> ·
    <a href="#ket-qua">📊 Kết quả</a> ·
    <a href="#xu-ly-loi">🛠️ Xử lý lỗi</a>
  </p>
  <p><b>Đồ án sinh viên | Mô hình nhỏ gọn | Chạy cục bộ trên CPU | Không dùng ASR pretrained</b></p>
</div>

---

## 01 · Giới thiệu dự án

VietASR-Lite là hệ thống Automatic Speech Recognition (ASR) tiếng Việt được xây dựng và huấn luyện từ đầu bằng PyTorch. Mục tiêu là làm chủ quy trình xử lý âm thanh, xây dựng mạng neural, huấn luyện, đánh giá và tích hợp ứng dụng thực tế trên máy có tài nguyên hạn chế.

<table>
  <tr><th>🎧 Đầu vào</th><th>🧠 Xử lý</th><th>📝 Đầu ra</th></tr>
  <tr><td>WAV / FLAC hoặc microphone<br/>1–15 giây, một người nói</td><td>Log-Mel → CNN → BiLSTM → CTC</td><td>Văn bản tiếng Việt có dấu thanh, chữ thường</td></tr>
</table>

- Không sử dụng trọng số pretrained của Whisper, PhoWhisper hoặc Wav2Vec 2.0.
- Nhận dạng cục bộ, không gửi âm thanh đến dịch vụ AI bên ngoài.
- Hỗ trợ upload, thu âm, chỉnh sửa văn bản và xuất TXT qua giao diện web.
- Hỗ trợ huấn luyện trên VIVOS, checkpoint, resume, đánh giá WER/CER.

> [!IMPORTANT]
> Đây là nguyên mẫu nghiên cứu. Mô hình VIVOS đang được cải thiện và chưa đạt chất lượng phiên âm tự do cao. Mô hình demo eSpeak (nếu có trong bản phát hành) chỉ được huấn luyện trên sáu câu tổng hợp, không đại diện cho khả năng nhận dạng người thật.

## 02 · Thành viên nhóm

| STT | Họ và tên |
|:--:|---|
| 01 | Đặng Thọ Ngọc |
| 02 | Võ Viết Minh |
| 03 | Nguyễn Trung Nghĩa |

## 03 · Công nghệ sử dụng

| Công nghệ | Vai trò |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| PyTorch | Tensor, CNN, BiLSTM, CTC Loss, backpropagation, AdamW |
| NumPy | Biểu diễn dữ liệu và cache đặc trưng `.npy` |
| SciPy | Resample tín hiệu âm thanh |
| SoundFile | Đọc và kiểm tra WAV/FLAC |
| HTML / CSS / JavaScript | Giao diện, thu âm và tương tác trình duyệt |
| Python HTTP Server | Máy chủ nhận dạng local (`serve.py`) |
| Git / GitHub | Quản lý phiên bản và phân phối mã nguồn |

Không bắt buộc cài CUDA, FFmpeg, Django, Node.js hay cơ sở dữ liệu để chạy giao diện chính. VS Code là công cụ soạn thảo tùy chọn.

## 04 · Dataset VIVOS

| Thuộc tính | Thông tin |
|---|---|
| Tên | VIVOS Vietnamese Speech Corpus |
| Đơn vị | AILAB, Trường Đại học Khoa học Tự nhiên, ĐHQG TP.HCM |
| Tác giả | Hieu-Thi Luong, Hai-Quan Vu |
| Công bố | 2016 |
| Quy mô | Khoảng 15 giờ 40 phút âm thanh |
| Tập train gốc | 11.660 đoạn, 46 người nói |
| Tập test gốc | 760 đoạn, 19 người nói |
| Tải xuống | Khoảng 1,5 GB |
| Giấy phép dữ liệu | CC BY-NC-SA 4.0; đọc điều kiện học thuật tại nguồn |

**Căn cứ về độ tin cậy:** nguồn công bố có tác giả và đơn vị rõ ràng, DOI, bài báo khoa học, bản chép lời đi kèm và tập kiểm thử tách người nói. Dữ liệu chủ yếu là câu đọc trong môi trường yên tĩnh, vì vậy không đại diện đầy đủ cho hội thoại tự nhiên hoặc giọng địa phương trong môi trường ồn.

- [Hồ sơ dữ liệu và tải VIVOS](https://zenodo.org/records/7068130)
- [DOI: 10.5281/zenodo.7068130](https://doi.org/10.5281/zenodo.7068130)
- [Bài báo khoa học trên ACL Anthology](https://aclanthology.org/W16-5207/)

## 05 · Quy trình và kiến trúc

### Quy trình xây dựng

```mermaid
flowchart TD
    A[VIVOS: WAV + transcript] --> B[Chia dữ liệu theo người nói]
    B --> C[Chuẩn hóa audio và văn bản]
    C --> D[Log-Mel 40 bins và tokenizer]
    D --> E[Dataset và DataLoader]
    E --> F[CNN + BiLSTM + Linear]
    F --> G[CTC Loss và AdamW]
    G --> H[Validation: WER và CER]
    H --> I[Checkpoint tốt nhất]
    I --> J[Đánh giá tập Test]
    I --> K[Ứng dụng web: inference]
```

### Kiến trúc mô hình

```mermaid
flowchart TD
    A[Audio mono 16 kHz] --> B[Log-Mel: 40 x T]
    B --> C[Conv2D: 1 đến 16 channels]
    C --> D[Conv2D: 16 đến 32 channels]
    D --> E[Reshape: B x T prime x 320]
    E --> F[BiLSTM 2 lớp: hidden 96 mỗi chiều]
    F --> G[Linear: 192 đến 95 lớp]
    G --> H[LogSoftmax]
    H --> I[Greedy CTC Decoder]
    I --> J[Văn bản tiếng Việt]
```

| Tham số | Giá trị |
|---|---:|
| Sampling rate | 16.000 Hz |
| FFT / window / hop | 512 / 400 / 160 mẫu |
| Mel bins | 40 |
| CNN channels | 16, 32 |
| BiLSTM | 2 lớp, hidden size 96 mỗi chiều |
| Vocabulary | 95 lớp, blank ID 0 |
| Dropout | 0,2 |
| Tổng tham số | 566.879 |
| Trọng số float32 | Khoảng 2,27 MB (không tính optimizer) |
| Loss / Optimizer | CTCLoss / AdamW |

CNN giảm trục tần số 4 lần và trục thời gian 2 lần; `T′ = ceil(T/2)`. BiLSTM học ngữ cảnh hai chiều, Linear dự đoán ký tự, CTC học căn chỉnh mà không cần nhãn từng frame. Khi nhận dạng, greedy decoder gộp ký tự giống nhau liên tiếp rồi loại blank.

## 06 · Cấu trúc thư mục

```text
VietASR-Lite/
├── src/
│   ├── core.py                 # Audio, tokenizer, mạng neural, decoder
│   ├── data.py                 # Dataset, dynamic padding
│   └── demo_decoder.py         # Đối chiếu giới hạn sáu câu demo
├── tests/
│   ├── smoke_test.py           # Kiểm thử pipeline bằng audio tổng hợp
│   ├── test_web.py             # Kiểm thử HTTP với checkpoint demo
│   └── browser_test.py         # Kiểm thử trình duyệt tùy chọn
├── web/index.html              # Giao diện chính
├── demo/                       # Dữ liệu tổng hợp (nếu được phân phối)
├── data/                       # Tạo khi tải/tiền xử lý VIVOS
│   ├── raw/vivos/
│   └── processed/
│       ├── train.csv
│       ├── validation.csv
│       ├── test.csv
│       └── train/, validation/, test/  # Cache .npy
├── checkpoints/                # Tạo khi huấn luyện hoặc lấy từ bản phát hành
│   ├── best_model.pth
│   ├── last_model.pth
│   ├── history.csv
│   └── demo/
├── results/                    # Kết quả kiểm thử đã lưu, nếu có
├── prepare_data.py
├── train_vivos.py
├── train.py
├── evaluate.py
├── predict.py
├── serve.py
├── app.py
├── make_demo.py
├── START_WINDOWS.bat
├── START_MAC_LINUX.sh
├── requirements.txt
├── .gitignore
└── README.md
```

> [!NOTE]
> `.gitignore` của v1.1 bỏ qua `data/`, `checkpoints/`, `*.pth` và `.venv/`. Vì thế clone mã nguồn **không đồng nghĩa** với tải dataset hoặc trọng số đã huấn luyện. Các thư mục này có thể chưa xuất hiện. Manifest `.csv` VIVOS lưu đường dẫn tuyệt đối đến `.npy`; cần tạo lại manifest bằng `prepare_data.py` nếu chuyển sang máy khác.

<a id="bat-dau"></a>

## 07 · Cài đặt từ đầu trên Windows

Hướng dẫn dưới đây dùng **Command Prompt (CMD)**, không phải PowerShell. Chạy từng lệnh theo thứ tự; nếu gặp lỗi, sửa trước khi chuyển bước.

### Bước 1 — Kiểm tra các yêu cầu

| Thành phần | Khuyến nghị |
|---|---|
| Hệ điều hành | Windows 10/11 64-bit |
| Python | 3.11 hoặc 3.12 64-bit |
| Git | Để clone repository; không cần nếu dùng ZIP |
| CPU | Có thể chạy CPU, bắt đầu 2 threads |
| RAM | Khuyến nghị từ 8 GB; phụ thuộc batch và thời lượng audio |
| Ổ đĩa | Nên còn từ 8–10 GB cho môi trường, archive, dữ liệu và cache; script yêu cầu tối thiểu 5 GiB tại bước tải/giải nén |
| Internet | Cần khi clone, cài thư viện, tải VIVOS; inference local không cần mạng |
| Trình duyệt | Edge/Chrome/Firefox có hỗ trợ microphone nếu cần thu âm |

Kiểm tra Git:

```cmd
git --version
```

Nếu chưa có Git, tải [Git for Windows](https://git-scm.com/download/win) hoặc chạy:

```cmd
winget install --id Git.Git -e
```

Kiểm tra Python:

```cmd
python --version
py -0p
where python
```

Nếu chưa có Python 3.11:

```cmd
winget install --id Python.Python.3.11 -e
```

Hoặc tải tại [python.org](https://www.python.org/downloads/windows/). Đóng và mở lại CMD sau khi cài đặt; chọn Python 64-bit. Nếu `winget` hoặc `py` không có, dùng bộ cài chính thức và kiểm tra PATH.

### Bước 2 — Clone mã nguồn từ GitHub

1. Mở repository GitHub của VietASR-Lite.
2. Nhấn **Code → Local → HTTPS** và sao chép URL.
3. Mở CMD, chọn nơi lưu dự án. Ví dụ ổ D (nếu máy không có D, thay bằng đường dẫn trên C):

```cmd
mkdir D:\Projects
cd /d D:\Projects
```

Nhập URL HTTPS thật khi CMD hỏi, sau đó clone:

```cmd
set /p REPO_URL=Dan URL HTTPS cua repository: 
git clone "%REPO_URL%" VietASR-Lite
cd VietASR-Lite
```

> Repository riêng tư yêu cầu tài khoản có quyền truy cập và xác thực GitHub. Không đưa token/mật khẩu vào README hoặc commit.

Kiểm tra đang ở đúng thư mục dự án:

```cmd
dir
git remote -v
dir train.py
dir requirements.txt
dir serve.py
```

Nếu tải qua **Code → Download ZIP**, giải nén và `cd /d` đến thư mục chứa `train.py`; không cần `git clone`. Không mở Terminal ở thư mục cha nếu dự án bị lồng hai cấp.

Mở VS Code (tùy chọn):

```cmd
code .
```

### Bước 3 — Tạo môi trường ảo riêng

```cmd
py -3.11 -m venv .venv
```

Nếu dùng Python 3.12 đã cài, thay lệnh trên bằng:

```cmd
py -3.12 -m venv .venv
```

Nếu không có launcher `py`, chỉ dùng `python -m venv .venv` sau khi đã kiểm tra `python --version` đúng phiên bản mong muốn.

Kích hoạt môi trường trong CMD:

```cmd
.venv\Scripts\activate.bat
```

Dấu nhắc sẽ có tiền tố `(.venv)`. Kiểm tra interpreter, phiên bản và kiến trúc:

```cmd
where python
python --version
python -c "import sys,struct; print(sys.executable); print('Bits:',struct.calcsize('P')*8)"
```

Đường dẫn Python đầu tiên phải thuộc `.venv\Scripts\python.exe`; `Bits: 64`.

<details>
<summary><b>Nếu sử dụng PowerShell thay vì CMD</b></summary>

```powershell
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn script, không cần thay đổi chính sách toàn hệ thống: chuyển sang CMD hoặc dùng trực tiếp `\.venv\Scripts\python.exe` với tiền tố `.` như sau:

```powershell
.\.venv\Scripts\python.exe -m pip --version
```

</details>

### Bước 4 — Cài đặt thư viện (CPU)

Cập nhật pip:

```cmd
python -m pip install --upgrade pip
```

Cài PyTorch CPU trước để tránh tải bộ CUDA không cần thiết:

```cmd
python -m pip install "torch>=2.2,<3" --index-url https://download.pytorch.org/whl/cpu
```

Cài phần phụ thuộc còn lại từ dự án:

```cmd
python -m pip install -r requirements.txt
```

Nội dung `requirements.txt` của v1.1:

```text
torch>=2.2,<3
numpy>=1.24,<3
scipy>=1.10,<2
soundfile>=0.12,<1
```

Nếu cần cài lại theo hướng dẫn chính thức: [PyTorch Start Locally](https://pytorch.org/get-started/locally/).

### Bước 5 — Kiểm tra môi trường đã sẵn sàng

```cmd
python -m pip check
```

```cmd
python -c "import torch,numpy,scipy,soundfile; print('torch:',torch.__version__); print('numpy:',numpy.__version__); print('scipy:',scipy.__version__); print('soundfile:',soundfile.__version__); print('CUDA:',torch.cuda.is_available()); print('ALL OK')"
```

Kết quả kỳ vọng: in được các phiên bản và `ALL OK`. `CUDA: False` hoàn toàn bình thường với bản CPU.

Kiểm tra CPU và ổ đĩa:

```cmd
python -c "import os,shutil; print('CPU logical threads:',os.cpu_count()); print('Free disk GiB:',round(shutil.disk_usage('.').free/1024**3,2))"
```

Kiểm tra pipeline bằng dữ liệu tổng hợp tự tạo (không cần tải VIVOS):

```cmd
python -m tests.smoke_test
```

Kết quả kỳ vọng:

```text
SMOKE TEST PASSED (synthetic audio only)
```

Smoke test chỉ kiểm chứng pipeline kỹ thuật, không phải độ chính xác trên tiếng người thật.

## 08 · Chọn cách chạy phù hợp

| Tình trạng sau khi clone | Hướng thực hiện |
|---|---|
| Chưa có bất kỳ checkpoint nào | Thực hiện mục 09 để tự huấn luyện VIVOS |
| Có `checkpoints/demo/best_model.pth` và dữ liệu demo | Chạy demo ngay ở mục 12; không cần train lại |
| Có `checkpoints/best_model.pth` từ VIVOS | Chạy inference ở mục 12; không cần tải dataset để phiên âm |
| Có `checkpoints/last_model.pth` từ VIVOS | Có thể resume ở mục 10 sau khi chuẩn bị dữ liệu tương ứng |

Kiểm tra file hiện có:

```cmd
dir checkpoints
dir checkpoints\demo
dir demo\test
```

Nếu thư mục không tồn tại, không phải lỗi cài thư viện; hãy huấn luyện hoặc lấy checkpoint do nhóm cung cấp qua kênh phân phối đáng tin cậy (nếu có). Không tải checkpoint không rõ nguồn gốc.

<a id="huan-luyen"></a>

## 09 · Huấn luyện VIVOS từ đầu

### Phương án A — Tự động (khuyến nghị lần đầu)

Đọc giấy phép tại [nguồn VIVOS](https://zenodo.org/records/7068130). Sau khi đồng ý với điều kiện sử dụng, chạy:

```cmd
python train_vivos.py --accept-academic-license --limit 500 --epochs 30 --batch-size 4 --threads 2
```

Lệnh này tải archive từ Zenodo, kiểm tra SHA-256, giải nén, chuẩn bị đặc trưng, huấn luyện mô hình mới và đánh giá checkpoint tốt nhất. Dữ liệu đã giải nén đúng cấu trúc sẽ được tái sử dụng.

Ví dụ log thực tế của lần huấn luyện đầu:

```text
train 500 skipped 1
validation 1149 skipped 1
test 760 skipped 0
Parameters: 566879
Epoch 1: train=4.8097 val=4.0293 WER=100.0% CER=100.0%
...
Complete. Run python serve.py and select VIVOS.
```

30 là số epoch tối đa; mặc định early stopping dừng khi CER validation không cải thiện trong 7 epoch. Không cần chạy cả phương án A và B cho cùng một lần huấn luyện.

> [!WARNING]
> `train_vivos.py` không có tham số `--resume` hoặc `--patience`. Chạy lại lệnh sẽ chuẩn bị dữ liệu và bắt đầu một phiên train mới, có thể ghi đè checkpoint/history. Muốn tiếp tục, dùng `train.py` theo mục 10. Nếu đã có mô hình, sao lưu trước.

### Phương án B — Thực hiện từng công đoạn thủ công

#### B1. Tải và giải nén dữ liệu

Tải `vivos.tar.gz` từ [Zenodo](https://zenodo.org/records/7068130). Tạo thư mục:

```cmd
if not exist data\raw mkdir data\raw
```

Chép archive vào `data\raw\vivos.tar.gz`. Kiểm tra SHA-256:

```cmd
certutil -hashfile data\raw\vivos.tar.gz SHA256
```

SHA-256 mà script v1.1 mong đợi:

```text
147477f7a7702cbafc2ee3808d1c142989d0dbc8d9fce8e07d5f329d5119e4ca
```

Nếu khớp và archive là bản chính thức, giải nén bằng `tar` có sẵn trên Windows hiện đại:

```cmd
tar -xzf data\raw\vivos.tar.gz -C data\raw
```

Nếu `tar` không có, dùng 7-Zip để giải nén `.gz` và `.tar` vào đúng thư mục. Kiểm tra:

```cmd
dir data\raw\vivos\train\prompts.txt
dir data\raw\vivos\test\prompts.txt
```

Cấu trúc yêu cầu:

```text
data/raw/vivos/
├── train/
│   ├── prompts.txt
│   └── waves/<speaker>/*.wav
└── test/
    ├── prompts.txt
    └── waves/<speaker>/*.wav
```

#### B2. Tiền xử lý 500 mẫu

```cmd
python prepare_data.py --root data/raw/vivos --limit 500 --seed 42
```

Script tách validation theo người nói (khoảng 10% người nói train), giữ nguyên test chính thức; chuẩn hóa mono 16 kHz, Unicode NFC, tạo Log-Mel 40 bins và lưu `.npy`. Loại mẫu không hợp lệ hoặc không đủ frame cho CTC. `--limit` chỉ giới hạn train, không giới hạn validation/test.

Kiểm tra manifest:

```cmd
dir data\processed
python -c "import csv; from pathlib import Path; print([(s,sum(1 for _ in csv.DictReader(open(Path('data/processed')/(s+'.csv'),encoding='utf-8')))) for s in ('train','validation','test')])"
```

#### B3. Huấn luyện mô hình mới

```cmd
python train.py --data data/processed --out checkpoints --epochs 30 --batch-size 4 --threads 2 --lr 0.001 --device cpu --patience 7
```

Mỗi epoch chạy train rồi validation; lưu checkpoint và lịch sử. Nếu muốn chạy đủ 30 epoch (trừ lỗi hoặc người dùng dừng), dùng `--patience 0` **thay cho** `--patience 7` ngay từ đầu.

#### B4. Kiểm tra checkpoint

```cmd
dir checkpoints\*.pth
type checkpoints\history.csv
```

| File | Nội dung |
|---|---|
| `best_model.pth` | Checkpoint có CER validation thấp nhất |
| `last_model.pth` | Trạng thái cuối, gồm trọng số, optimizer, scheduler và epoch |
| `history.csv` | Training Loss, Validation Loss, WER, CER theo epoch (WER/CER dạng tỷ lệ 0–1, có thể >1) |

#### B5. Đánh giá Test

```cmd
python evaluate.py --model checkpoints/best_model.pth --manifest data/processed/test.csv
```

#### B6. Chạy web

```cmd
python serve.py
```

Mở [http://127.0.0.1:8765](http://127.0.0.1:8765) và chọn VIVOS.

## 10 · Tiếp tục huấn luyện và mở rộng dữ liệu

### Bước 1 — Xác định epoch hiện tại

```cmd
python -c "import torch; c=torch.load('checkpoints/last_model.pth',map_location='cpu',weights_only=True); print('Epoch:',c['epoch']); print('Best CER:',c['best']); print('LR:',c['optimizer']['param_groups'][0]['lr'])"
```

```cmd
type checkpoints\history.csv
```

### Bước 2 — Sao lưu trước khi thay đổi dữ liệu

Dừng tiến trình train trước khi sao lưu. Chọn tên thư mục mới nếu đã có bản sao cùng tên:

```cmd
xcopy checkpoints checkpoints_backup_500 /E /I /H
```

Có thể sao lưu manifest giai đoạn cũ (các file `.npy` được tái tạo theo seed và cấu hình cũ):

```cmd
if not exist manifests_backup_500 mkdir manifests_backup_500
copy data\processed\*.csv manifests_backup_500\
```

Đánh giá checkpoint cũ và lưu kết quả trước khi train tiếp:

```cmd
python evaluate.py --model checkpoints/best_model.pth --manifest data/processed/test.csv > test_before_resume.txt
type test_before_resume.txt
```

### Bước 3 — Resume trên cùng 500 mẫu nếu dừng sớm

Ví dụ checkpoint dừng ở epoch 13, muốn tiếp tục đến epoch 30:

```cmd
python train.py --epochs 30 --batch-size 4 --threads 2 --resume checkpoints/last_model.pth --patience 0
```

`--epochs` là **epoch tổng cộng**, không phải số epoch chạy thêm. `--resume` khôi phục cả optimizer, learning rate, scheduler, best CER và bộ đếm early stopping; `--lr` không tự ghi đè LR đã lưu. `--patience 0` vô hiệu hóa dừng sớm. Dùng `last_model.pth` để resume thông thường.

### Bước 4 — Mở rộng dữ liệu từ 500 lên 2.000 mẫu

Chỉ chạy khi không còn tiến trình đang dùng manifest. Giữ seed để tách người nói nhất quán:

```cmd
python prepare_data.py --root data/raw/vivos --limit 2000 --seed 42
```

Kiểm tra log `train 2000 ...` và tập validation/test. Ví dụ checkpoint hiện tại ở epoch 30, chạy tiếp đến epoch 50:

```cmd
python train.py --epochs 50 --batch-size 4 --threads 4 --resume checkpoints/last_model.pth --patience 0
```

Nếu CPU ít luồng hoặc máy quá tải, dùng `--threads 2`, giảm batch còn 1–2 nếu thiếu RAM. Đo thời gian một epoch rồi chọn số epoch phù hợp; không cam kết hoàn tất trong một khoảng thời gian cố định.

<details>
<summary><b>Tự động đọc epoch hiện tại và chạy thêm 10 epoch</b></summary>

```cmd
python -c "import torch,sys,subprocess; c=torch.load('checkpoints/last_model.pth',map_location='cpu',weights_only=True); e=int(c['epoch']); print('Current:',e,'Target:',e+10,flush=True); subprocess.run([sys.executable,'train.py','--epochs',str(e+10),'--batch-size','4','--threads','2','--resume','checkpoints/last_model.pth','--patience','0'],check=True)"
```

</details>

### Bước 5 — Huấn luyện toàn bộ VIVOS (tùy chọn)

Chỉ thực hiện nếu có đủ thời gian và tài nguyên. Sao lưu checkpoint trước, không dùng lệnh này song song với training đang chạy.

```cmd
python prepare_data.py --root data/raw/vivos --limit 0 --seed 42
```

`--limit 0` dùng toàn bộ tập train hợp lệ sau khi tách validation. Ví dụ tiếp tục đến epoch 100, dừng sớm sau 15 epoch không cải thiện (lưu ý bộ đếm cũ được khôi phục):

```cmd
python train.py --epochs 100 --batch-size 4 --threads 2 --resume checkpoints/last_model.pth --patience 15
```

### Bước 6 — Dừng và đánh giá lại

Nên đợi log của epoch hoàn thành xuất hiện rồi nhấn `Ctrl+C` nếu cần dừng. Không ngắt đúng lúc chương trình đang ghi checkpoint; công việc sau lần lưu gần nhất có thể mất. Tránh Sleep khi training.

```cmd
python evaluate.py --model checkpoints/best_model.pth --manifest data/processed/test.csv > test_after_resume.txt
type test_after_resume.txt
```

So sánh trên cùng tập test, không dùng test để lựa chọn tham số. Chỉ ghi nhận kết quả thực tế, không coi mục tiêu kỳ vọng là kết quả.

## 11 · Tham số dòng lệnh

Xem hướng dẫn trực tiếp từ mã nguồn:

```cmd
python train_vivos.py --help
python prepare_data.py --help
python train.py --help
python evaluate.py --help
python predict.py --help
python serve.py --help
```

| Tham số `train.py` | Mặc định | Ý nghĩa |
|---|---|---|
| `--data` | `data/processed` | Thư mục manifest |
| `--out` | `checkpoints` | Nơi lưu trọng số và history |
| `--epochs` | `30` | Epoch tổng cộng tối đa |
| `--batch-size` | `4` | Số mẫu mỗi batch |
| `--threads` | `2` | Số luồng PyTorch CPU |
| `--lr` | `0.001` | LR khởi tạo khi train mới |
| `--device` | `cpu` | `cpu` hoặc `cuda` (cần PyTorch/GPU tương thích) |
| `--patience` | `7` | Early stopping theo CER, `0` để tắt |
| `--scheduler-patience` | `2` | Patience giảm LR theo validation loss |
| `--resume` | Không | Đường dẫn checkpoint đầy đủ |
| `--overfit` | Không | Dùng train làm validation chỉ để debug |

<a id="ung-dung"></a>

## 12 · Chạy và kiểm thử ứng dụng

### Cách 1 — Giao diện web (chính)

Mỗi lần mở CMD mới, vào đúng thư mục dự án và kích hoạt venv:

```cmd
cd /d D:\Projects\VietASR-Lite
.venv\Scripts\activate.bat
python serve.py
```

Thay đường dẫn bằng vị trí thực tế nếu khác. Terminal in địa chỉ:

```text
VietASR-Lite: http://127.0.0.1:8765
```

<div align="center">
  <h3>🖥️ VietASR-Lite Local Web Interface</h3>
  <table>
    <tr><th>1. Nguồn âm thanh</th><th>2. Nhận dạng</th><th>3. Kết quả</th></tr>
    <tr><td>Upload WAV/FLAC<br/>hoặc Thu âm</td><td>Chọn VIVOS<br/>Nhấn nhận dạng</td><td>Đọc/chỉnh sửa<br/>Sao chép hoặc xuất TXT</td></tr>
  </table>
  <p><i>Sơ đồ chức năng — không phải ảnh chụp giao diện thực tế.</i></p>
  <p><a href="http://127.0.0.1:8765"><b>Mở ứng dụng local (sau khi server chạy)</b></a></p>
</div>

- Chọn **VIVOS** khi đã có `checkpoints/best_model.pth`.
- Upload WAV/FLAC chứa giọng nói rõ, dài 1–15 giây, tối đa 12 MiB cho API web; hoặc cấp quyền microphone và thu âm.
- Nhấn nhận dạng, kiểm tra văn bản, chỉnh sửa và xuất TXT.
- Chọn Demo tổng hợp nếu có checkpoint demo; phần gợi ý giới hạn sáu câu không phải nhận dạng tự do.
- Dừng máy chủ bằng `Ctrl+C`.

Có thể chạy `START_WINDOWS.bat` để tự cài thư viện còn thiếu và mở server. File này không tự train hoặc tải checkpoint VIVOS. Nếu cổng 8765 bận:

```cmd
python serve.py --port 8766
```

Mở `http://127.0.0.1:8766`. Server chỉ lắng nghe loopback; không mở cổng ra Internet.

### Cách 2 — Nhận dạng bằng CLI

Đặt file `test.wav` trong thư mục dự án:

```cmd
python predict.py test.wav --model checkpoints/best_model.pth
```

Hoặc dùng đường dẫn đầy đủ, đặt trong dấu ngoặc kép nếu có khoảng trắng:

```cmd
python predict.py "D:\Audio\test.wav" --model checkpoints/best_model.pth
```

### Cách 3 — Kiểm tra demo có sẵn (nếu có dữ liệu và trọng số)

```cmd
python predict.py demo/test/01_1.wav --model checkpoints/demo/best_model.pth
python evaluate.py --model checkpoints/demo/best_model.pth --manifest demo/test.csv
python -m tests.test_web
```

Nếu manifest demo dùng đường dẫn không tồn tại, sửa đường dẫn hoặc tạo lại demo theo mã nguồn (`make_demo.py` cần eSpeak). Không cần eSpeak khi đã có WAV/checkpoint demo hợp lệ. Không dùng kết quả demo tổng hợp làm kết quả VIVOS.

### Kiểm thử HTTP

Khi server đang chạy, mở CMD khác và gọi endpoint thông tin:

```cmd
curl http://127.0.0.1:8765/api/info
```

Gửi audio trực tiếp (chọn đúng checkpoint VIVOS):

```cmd
curl -X POST --data-binary "@test.wav" -H "Content-Type: audio/wav" http://127.0.0.1:8765/api/recognize/vivos
```

Phản hồi JSON chứa `text`, `candidate`, `elapsed_ms`, `mode`, `duration` hoặc `error` nếu dữ liệu không hợp lệ.

<a id="ket-qua"></a>

## 13 · Kết quả thực nghiệm (cập nhật đến epoch 31)

| Epoch | Train Loss | Val Loss | Val WER | Val CER |
|---:|---:|---:|---:|---:|
| 1 | 4,8097 | 4,0293 | 100,00% | 100,00% |
| 6 | 3,2891 | 3,2186 | 103,79% | 68,27% |
| 13 | 2,7673 | 2,7904 | 100,95% | 69,14% |
| 20 | 2,0369 | 2,1193 | 97,87% | 56,66% |
| 26 | 1,6533 | 1,8518 | 94,65% | 49,82% |
| 30 | 1,4325 | 1,7526 | 91,79% | 46,97% |
| **31** | **1,6252** | **1,5734** | **87,50%** | **43,60%** |

<div align="center">
  <table>
    <tr><th>Validation CER — Epoch 1</th><th>Validation CER — Epoch 31</th></tr>
    <tr><td><h2>100%</h2></td><td><h2>43,60%</h2></td></tr>
    <tr><td colspan="2">Giảm 56,40 điểm phần trăm</td></tr>
  </table>
</div>

Giai đoạn 1 sử dụng 500 mẫu. Early stopping dừng tại epoch 13, sau đó resume đến epoch 30; epoch 31 thuộc giai đoạn mở rộng theo cấu hình 2.000 mẫu (xác nhận manifest khi công bố kết quả). Kết quả test của lần dừng đầu (checkpoint epoch 6): Loss 3,1981; WER 104,44%; CER 68,58%. **Test cuối giai đoạn 2 chưa được cung cấp**. Không so sánh trực tiếp Test với Validation như cùng một tập. Việc tăng đồng thời dữ liệu và epoch không cho phép quy toàn bộ cải thiện cho một yếu tố.

WER = (S + D + I) / N, với S là thay thế, D là xóa, I là chèn, N là số đơn vị tham chiếu. WER của dự án tách theo khoảng trắng (thường tương ứng âm tiết tiếng Việt); CER tương tự ở cấp ký tự, tính cả khoảng trắng. WER có thể vượt 100%. CER không phải tỷ lệ câu đúng.

Nếu muốn đính kèm biểu đồ đã có, đặt các file `vietasr_loss.png`, `vietasr_error.png` vào `docs/` rồi thêm liên kết Markdown đến chúng. Không tạo liên kết ảnh hỏng khi các file chưa được đưa lên Git.

## 14 · Khó khăn và giải pháp

| Vấn đề | Cách xử lý |
|---|---|
| Máy có tài nguyên hạn chế | 566.879 tham số, CPU, batch nhỏ, cache Log-Mel |
| `No module named 'torch'` | Kích hoạt đúng venv và cài PyTorch CPU |
| Dataset tải chậm/lớn | Tải một lần, xác minh checksum và tái sử dụng |
| Audio ngoài 1–15 giây hoặc văn bản có chữ số | Bỏ qua mẫu không hợp lệ và thống kê |
| CTC giai đoạn đầu sinh ít ký tự | Theo dõi CER, validation loss và dự đoán; không kết luận chỉ dựa vào loss |
| Early stopping tại epoch 13 | Resume checkpoint và điều chỉnh patience |
| WER vẫn cao | Cần thêm dữ liệu đa dạng, thời gian huấn luyện, cải tiến decoder |

<a id="xu-ly-loi"></a>

## 15 · Xử lý lỗi thường gặp

<details>
<summary><b>❌ ModuleNotFoundError: No module named 'torch'</b></summary>

```cmd
.venv\Scripts\activate.bat
where python
python -m pip install "torch>=2.2,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__)"
```

Nếu không muốn kích hoạt venv, dùng interpreter trực tiếp:

```cmd
.venv\Scripts\python.exe -c "import torch; print(torch.__version__)"
```

</details>

<details>
<summary><b>❌ ERROR: No matching distribution found</b></summary>

Kiểm tra `python --version`, Python 64-bit, phiên bản PyTorch hỗ trợ hệ điều hành. Dùng môi trường mới với Python 3.11 hoặc 3.12:

```cmd
py -3.11 -m venv .venv311
.venv311\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install "torch>=2.2,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Không cần xóa Python 3.14 hoặc môi trường cũ.

</details>

<details>
<summary><b>❌ FileNotFoundError: train.csv / prompts.txt / .npy</b></summary>

Kiểm tra đang ở thư mục gốc dự án và VIVOS đã giải nén đúng cấp. Sau khi chuyển máy, tạo lại manifest vì đường dẫn `.npy` là tuyệt đối.

```cmd
dir train.py
dir data\raw\vivos\train\prompts.txt
python prepare_data.py --root data/raw/vivos --limit 500 --seed 42
```

Thay 500 bằng số mẫu cần sử dụng. Không chạy lại preprocessing khi training đang chạy.

</details>

<details>
<summary><b>❌ FileNotFoundError: best_model.pth hoặc VIVOS không xuất hiện</b></summary>

Git bỏ qua checkpoint. Kiểm tra:

```cmd
dir checkpoints\best_model.pth
```

Nếu chưa có, train theo mục 09 hoặc lấy checkpoint chính thức do nhóm cung cấp (nếu có). Đặt đúng đường dẫn. Nếu file tải từ nơi khác không tương thích vocabulary/kiến trúc, không cố nạp vào model.

</details>

<details>
<summary><b>❌ Dataset tải lỗi hoặc checksum mismatch</b></summary>

Kiểm tra kết nối, dung lượng đĩa, URL và hash. Archive `.part` là bản chưa hoàn thành; script tải lại nếu chưa có archive hợp lệ. Nếu archive đã có nhưng checksum sai, đổi tên hoặc xóa riêng archive hỏng rồi tải lại từ nguồn chính thức; không xóa dữ liệu đã giải nén hợp lệ hay checkpoint. Có thể dùng phương án B.

</details>

<details>
<summary><b>⚠️ WER/CER = 100% hoặc WER lớn hơn 100%</b></summary>

CTC có thể thiên về blank trong giai đoạn đầu. WER >100% có thể do chèn thêm âm tiết. Theo dõi văn bản dự đoán thực tế và validation, không chỉ loss. Nếu không cải thiện, kiểm tra dữ liệu, độ dài CTC, decoder và khả năng overfit một tập nhỏ.

```cmd
python prepare_data.py --root data/raw/vivos --limit 50 --out data/debug
python train.py --data data/debug --out checkpoints/debug --epochs 50 --overfit --batch-size 4 --threads 2
```

Thực nghiệm debug dùng train làm validation; không báo cáo đó là độ chính xác trên dữ liệu mới.

</details>

<details>
<summary><b>⚠️ Training kết thúc trước số epoch yêu cầu</b></summary>

Kiểm tra `history.csv` và checkpoint. Early stopping mặc định là 7 epoch không cải thiện CER. Ví dụ muốn tiếp tục đến epoch 50:

```cmd
python train.py --epochs 50 --resume checkpoints/last_model.pth --batch-size 4 --threads 2 --patience 0
```

Nếu đã đạt epoch 50 hoặc cao hơn, chọn mục tiêu lớn hơn. Không chạy lại `train_vivos.py` nếu mục đích là resume.

</details>

<details>
<summary><b>⚠️ Máy bị quá tải hoặc thiếu RAM</b></summary>

Dừng an toàn sau khi lưu checkpoint. Giảm batch và threads; ví dụ resume đến epoch 50:

```cmd
python train.py --epochs 50 --resume checkpoints/last_model.pth --batch-size 2 --threads 1 --patience 0
```

Nếu huấn luyện mới, bỏ `--resume` và dùng thư mục `--out` mới để không ghi đè kết quả cũ.

</details>

<details>
<summary><b>❌ Không thu âm được hoặc không mở được web</b></summary>

Kiểm tra quyền microphone trong trình duyệt và Windows, truy cập bằng `http://127.0.0.1:8765`, giữ CMD máy chủ mở. Nếu cổng bận, chạy `python serve.py --port 8766`. Thử upload WAV/FLAC trước để tách lỗi microphone khỏi lỗi mô hình. Audio im lặng hoặc ngoài 1–15 giây có thể bị từ chối.

</details>

## 16 · Cập nhật mã nguồn bằng Git

Sau khi clone, để lấy phiên bản mới (không thực hiện khi có training đang chạy):

```cmd
git status
git pull --ff-only
```

Nếu có thay đổi cục bộ, lưu/commit phù hợp trước khi pull; không dùng `git reset --hard` để xử lý tùy tiện. Kiểm tra lại requirements sau cập nhật:

```cmd
python -m pip install -r requirements.txt
```

Để cập nhật riêng README (chỉ dành cho thành viên có quyền push), đặt file này tại thư mục gốc repository:

```cmd
git add README.md
git commit -m "docs: add complete VietASR-Lite setup and training guide"
git push
```

Không commit `.venv/`, toàn bộ VIVOS, cache hoặc checkpoint tùy tiện. Nếu nhóm phân phối checkpoint qua Release hoặc kho lưu trữ riêng, kiểm tra giấy phép dữ liệu, quyền phân phối và nguồn gốc, rồi ghi rõ đường dẫn tải và hash đã xác minh trong README. Không đưa thông tin cá nhân, token hoặc âm thanh không được đồng ý chia sẻ lên repository.

## 17 · Hạn chế và hướng phát triển

- CER đã giảm nhưng WER còn cao; chưa đạt chất lượng sử dụng đại trà.
- Không hỗ trợ nhiều người nói đồng thời, streaming, phục hồi dấu câu/chữ hoa.
- Chưa đánh giá đầy đủ giọng miền khác, tiếng ồn và hội thoại tự nhiên.
- Hướng tiếp theo: tăng dữ liệu, chuẩn hóa chữ số, SpecAugment, beam search và language model tự xây dựng; đo RTF, RAM và đánh giá giọng mới.

## 18 · Tài liệu tham khảo

1. Luong & Vu (2016), VIVOS. [Zenodo DOI](https://doi.org/10.5281/zenodo.7068130).
2. Luong & Vu (2016), *A non-expert Kaldi recipe for Vietnamese Speech Recognition System*. [ACL Anthology](https://aclanthology.org/W16-5207/).
3. Amodei et al. (2016), *Deep Speech 2: End-to-End Speech Recognition in English and Mandarin*. [PMLR](https://proceedings.mlr.press/v48/amodei16.html).
4. Graves et al. (2006), *Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks*. [DOI](https://doi.org/10.1145/1143844.1143891).
5. [PyTorch CTCLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html).
6. [GitHub Docs: Cloning a repository](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository).
7. [GitHub Docs: Creating diagrams](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/creating-diagrams).

Giấy phép VIVOS không tự động là giấy phép mã nguồn của dự án. Kiểm tra file `LICENSE` nếu nhóm đã công bố; không tự gán MIT hoặc giấy phép khác khi chưa được nhóm quyết định.

---

<div align="center">
  <h3>VietASR-Lite</h3>
  <p>Đặng Thọ Ngọc · Võ Viết Minh · Nguyễn Trung Nghĩa</p>
  <p><em>Nhỏ gọn — Tự huấn luyện — Đánh giá trung thực</em></p>
  <p><a href="#bat-dau">↑ Quay lại hướng dẫn cài đặt</a></p>
</div>
