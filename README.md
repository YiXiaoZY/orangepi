# Orange Pi Vision Security System

English | [简体中文](README.zh-CN.md)

An embedded security solution based on an **Orange Pi 5 + USB camera**: pedestrian detection, multi-object tracking, face recognition and stranger alerts, with **remote inference on a PC**, **serial door control** and a **web monitoring dashboard**.

```
Orange Pi (capture)                PC (inference)
  USB camera                         YOLOv8 + ByteTrack + FaceNet
  capture ──JPEG──HTTP POST──►      /api/infer inference
  OpenCV window ◄──JSON boxes/names── face matching + alerts
  serial open/close ◄── results      dashboard / status API
```

---

## Features

| Module | Description |
|------|------|
| Pedestrian detection | YOLOv8n detection + ByteTrack cross-frame tracking |
| Face recognition | FaceNet embeddings, 1:N matching against a SQLite face database |
| Stranger alerts | Automatic snapshots of unmatched people, with cooldown and deduplication |
| Remote inference | The Orange Pi only captures and displays; the PC does the computing (~30 fps display on a LAN) |
| Serial door control | Sends `open` when a known person is recognized and `close` after they leave (configurable debounce) |
| Dashboard | Status-only web page on the PC, without a live video stream |
| Local inference | The full pipeline can also run on the Orange Pi itself (requires torch, etc.) |

---

## Tech stack

- **Detection / tracking**: Ultralytics YOLOv8, ByteTrack
- **Face recognition**: facenet-pytorch, MediaPipe BlazeFace
- **Inference service**: FastAPI + Uvicorn
- **Embedded side**: OpenCV, pyserial
- **Storage**: SQLite + local photo directory
- **Learning examples**: `tensflaw/` contains TensorFlow / MediaPipe starter scripts

---

## Project structure

```
te/
├── security/                 # core security code
│   ├── remote_server.py      # PC inference service + monitoring API
│   ├── remote_client.py      # thin Orange Pi client (capture / display / heartbeat / serial)
│   ├── pipeline.py           # full local inference pipeline
│   ├── inference_engine.py   # inference engine (detection + tracking + recognition)
│   ├── face_database.py      # face database management
│   ├── serial_gate.py        # serial door control
│   ├── dashboard.html        # dashboard page
│   └── config.py             # global parameters
├── scripts/
│   └── ssh_pi.py             # deploy to / manage the Orange Pi from the PC
├── models/                   # model weights (large files use Git LFS)
├── data/
│   ├── face_db/              # face photos (one subdirectory per person)
│   └── videos/               # test videos
├── tensflaw/                 # TensorFlow learning examples
├── DEPLOY_ORANGEPI5.md       # detailed local deployment guide (Chinese)
└── REMOTE_DEPLOY.md          # detailed remote inference guide (Chinese)
```

---

## Quick start

### Requirements

| Side | Hardware / OS | Python |
|----|-----------|--------|
| PC | Windows / Linux, a GPU or a strong CPU recommended | 3.10+, conda environment `face_detetor` |
| Orange Pi | Orange Pi 5, Orange Pi OS / Debian 64-bit | 3.10+ |

### 1. Clone the project

```bash
git clone git@github.com:YiXiaoZY/orangepi.git
cd orangepi
```

### 2. Download the models (required the first time)

```bash
# Works on either the PC or the Orange Pi
python -m security.download_models
```

Model files: `yolov8n.pt`, `blaze_face_short_range.tflite`, `20180402-114759-vggface2.pt` (about 107 MB).  
If the Orange Pi has an unstable network, download them on the PC and copy them to the board's `models/` directory with `scp`.

### 3. Enroll faces

Put photos in `data/face_db/<name>/*.jpg`, then run:

```bash
python -m security.enroll
```

### 4. Option A: remote inference (recommended)

**On the PC:**

```powershell
conda activate face_detetor
pip install -r requirements-remote.txt
# Also required: torch, ultralytics, facenet-pytorch, mediapipe, opencv, etc.

python -m security.remote_server --host 0.0.0.0 --port 8765
```

Dashboard: `http://<PC LAN IP>:8765/`

**On the Orange Pi:**

```bash
pip install requests opencv-python-headless

python3 -m security.remote_client \
  --server http://<PC_IP>:8765 \
  --camera --device 0 --profile --display-fps 30
```

**Sync code from the PC to the board:**

```powershell
python scripts/ssh_pi.py setup-key   # set up passwordless SSH the first time
python scripts/ssh_pi.py deploy      # sync code
python scripts/ssh_pi.py status      # check connectivity
```

If SSH key login is not available, set the `PI_PASSWORD` environment variable to the board's SSH password first.

See [REMOTE_DEPLOY.md](REMOTE_DEPLOY.md) for details.

### 5. Option B: local inference on the Orange Pi

```bash
pip install -r requirements-orangepi.txt
python3 -m security.run_security --camera --device 0
```

See [DEPLOY_ORANGEPI5.md](DEPLOY_ORANGEPI5.md) for details.

---

## Serial door control

Sends `open` to the serial port once a known person has been recognized steadily for a short time, and `close` after the person leaves.

```bash
# Test the serial port manually
python3 -m security.serial_test pulse --hold 3
```

The main parameters are in `security/config.py`:

| Parameter | Default | Description |
|------|--------|------|
| `SERIAL_DEVICE` | `auto` | Serial device path |
| `SERIAL_OPEN_STABLE_SEC` | `0.35` | How long recognition must be continuous before opening |
| `SERIAL_CLOSE_DELAY_SEC` | `0.8` | How long after the person leaves before closing |
| `SERIAL_MIN_OPEN_HOLD_SEC` | `0.5` | Minimum time the door stays open |

---

## API (PC inference service)

| Endpoint | Method | Description |
|------|------|------|
| `/` | GET | Dashboard |
| `/health` | GET | Health check |
| `/api/infer` | POST | Upload a JPEG frame; returns boxes and recognition results |
| `/api/status` | GET | Service status |
| `/api/heartbeat` | POST | Orange Pi heartbeat |

---

## Troubleshooting

| Symptom | Fix |
|------|------|
| Model download times out | Run `download_models` on the PC, then copy the files to the board with `scp` |
| Client cannot reach the PC | Check that the service is running, the IP / port are correct, and the firewall allows 8765 |
| Video but no boxes | Wait a few seconds after a person enters the frame; check the PC terminal log |
| Face database is empty | Run `python -m security.enroll` on the **PC** |
| Door motor jitters | Increase `SERIAL_OPEN_STABLE_SEC` and `SERIAL_CLOSE_DELAY_SEC` |

---

## License

This project is for learning and research only. Model weights are subject to the licenses of their upstream projects.
