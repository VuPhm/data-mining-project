"""
Ứng dụng Web Demo nhận diện hoạt động con người (DSADS — UCI)
Thiết kế trực quan tập trung vào 4 kịch bản nhận diện thực tế trên tập Test (p7–p8),
đồng bộ hoàn toàn với notebook mới nhất (colab/DSADS_HAR_Colab.ipynb) và models/.

Chế độ mặc định (Demo trình bày):
  - 4 kịch bản thực tế bấm 1 click: Ngồi (tư thế tĩnh), Chạy bộ (cardio),
    Lên cầu thang (vận động gần giống), Đứng trong thang máy (ca khó ranh giới).
  - Hiển thị trực quan dạng sóng gia tốc 3 trục + 4 thẻ dự đoán so sánh trực tiếp
    (SVM Baseline, UMAP+SVM, InceptionTime, TST) + bản đồ UMAP 2D làm nổi bật nhóm liên quan.
Chế độ nâng cao (Tab phụ):
  - Chọn bất kỳ mẫu nào trong 2.280 mẫu Test (p7–p8), tải mẫu ra .txt hoặc tải lên tệp .txt/.csv (125×45),
    và xem bảng tổng hợp hiệu năng đã xác minh.
"""
import io
import json
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from src.features import extract_features

try:
    import streamlit as st
except ImportError:
    st = None

try:
    import joblib
except ImportError:
    joblib = None

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


# ==============================================================================
# 1. HẰNG SỐ, NHÃN CHUẨN UCI DSADS & 4 KỊCH BẢN DEMO THỰC TẾ
# ==============================================================================
ACTIVITY_LIST = [
    "a01: Ngồi",
    "a02: Đứng",
    "a03: Nằm ngửa",
    "a04: Nằm nghiêng phải",
    "a05: Lên cầu thang",
    "a06: Xuống cầu thang",
    "a07: Đứng trong thang máy",
    "a08: Đi lại trong thang máy",
    "a09: Đi bộ trong bãi xe",
    "a10: Đi máy chạy bộ (phẳng)",
    "a11: Đi máy chạy bộ (dốc 15°)",
    "a12: Chạy trên máy chạy bộ",
    "a13: Tập máy bước chân",
    "a14: Tập máy đạp trượt",
    "a15: Đạp xe tại chỗ (ngang)",
    "a16: Đạp xe tại chỗ (đứng)",
    "a17: Chèo thuyền",
    "a18: Nhảy tại chỗ",
    "a19: Chơi bóng rổ",
]
ACTIVITY_NAMES = {idx: name for idx, name in enumerate(ACTIVITY_LIST)}

# 4 kịch bản nhận diện thiết thực (mẫu thật trong tập Test p7–p8)
PRACTICAL_SCENARIOS = [
    {
        "id": "sit",
        "icon": "🪑",
        "title": "1. Tư thế tĩnh — Ngồi",
        "subtitle": "Nhắc ít vận động trên smartwatch",
        "sample_idx": 360,
        "story": (
            "Sóng gia tốc gần như phẳng, chủ yếu mang thông tin hướng trọng lực trên 3 trục. "
            "Thử xem mô hình nào nhận diện chính xác tư thế tĩnh của người mới (p7)."
        ),
        "focus_classes": [0, 1, 2, 14],  # a01 Ngồi, a02 Đứng, a03 Nằm, a15 Đạp xe ngang
    },
    {
        "id": "run",
        "icon": "🏃",
        "title": "2. Cardio — Chạy bộ",
        "subtitle": "Theo dõi cường độ tập luyện",
        "sample_idx": 5700,
        "story": (
            "Tín hiệu gia tốc dao động tuần hoàn với tần số cao và biên độ lớn. "
            "Đây là dạng tín hiệu đặc trưng mạnh — cả 4 mô hình đều thể hiện rõ khả năng phân loại."
        ),
        "focus_classes": [11, 8, 9, 17],  # a12 Chạy, a09 Đi bộ, a10 Máy chạy phẳng, a18 Nhảy
    },
    {
        "id": "stairs",
        "icon": "🪜",
        "title": "3. Vận động gần giống — Lên cầu thang",
        "subtitle": "Phân biệt leo thang với đi/chạy bộ",
        "sample_idx": 2280,
        "story": (
            "Dao động tuần hoàn nhưng nhịp chậm và phân bố lực khác chạy bộ. "
            "Minh họa sự khác biệt giữa SVM / CNN 1D (bắt mẫu cục bộ tốt) và Transformer (TST)."
        ),
        "focus_classes": [4, 5, 8, 11],  # a05 Lên thang, a06 Xuống thang, a09 Đi bộ, a12 Chạy
    },
    {
        "id": "elevator",
        "icon": "🛗",
        "title": "4. Ca khó ranh giới — Thang máy",
        "subtitle": "Đứng yên vs đi lại nhẹ trong thang máy",
        "sample_idx": 3310,
        "story": (
            "Cặp lớp khó phân biệt nhất trên DSADS (a07 vs a08) vì tín hiệu gần giống nhau. "
            "Cho thấy trực tiếp vì sao SVM (315D) tổng quát hóa tốt hơn Deep Learning trên người mới (p8)."
        ),
        "focus_classes": [6, 7, 1, 0],  # a07 Đứng thang máy, a08 Đi lại thang máy, a02 Đứng, a01 Ngồi
    },
]

BODY_POSITIONS = {
    "Thân người (Torso — T)": 0,
    "Cánh tay phải (Right Arm — RA)": 9,
    "Cánh tay trái (Left Arm — LA)": 18,
    "Chân phải (Right Leg — RL)": 27,
    "Chân trái (Left Leg — LL)": 36,
}

SENSOR_TYPES = {
    "Gia tốc kế (Acc — m/s²)": (0, ["X_acc", "Y_acc", "Z_acc"]),
    "Con quay hồi chuyển (Gyro — rad/s)": (3, ["X_gyro", "Y_gyro", "Z_gyro"]),
    "Từ kế (Mag — Gauss)": (6, ["X_mag", "Y_mag", "Z_mag"]),
}


# ==============================================================================
# 2. KIẾN TRÚC PYTORCH (tương thích cả checkpoint models/ lẫn Colab notebook)
# ==============================================================================
if nn is not None:
    class _InceptionModule1D(nn.Module):
        def __init__(self, in_channels, num_filters=32, kernel_sizes=(9, 19, 39), bottleneck_channels=32):
            super().__init__()
            use_bn = bottleneck_channels is not None and in_channels > bottleneck_channels
            self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False) if use_bn else None
            conv_in = bottleneck_channels if use_bn else in_channels
            self.convs = nn.ModuleList([
                nn.Conv1d(conv_in, num_filters, kernel_size=k, padding=k // 2, bias=False)
                for k in kernel_sizes
            ])
            self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
            self.conv_pool = nn.Conv1d(in_channels, num_filters, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm1d(num_filters * (len(kernel_sizes) + 1))
            self.relu = nn.ReLU()

        def forward(self, x):
            in_x = self.bottleneck(x) if self.bottleneck is not None else x
            target_len = x.size(2)
            conv_outputs = [conv(in_x)[:, :, :target_len] for conv in self.convs]
            pool_out = self.conv_pool(self.maxpool(x))[:, :, :target_len]
            return self.relu(self.bn(torch.cat(conv_outputs + [pool_out], dim=1)))

    class _InceptionBlock1D(nn.Module):
        def __init__(self, in_channels, num_filters=32):
            super().__init__()
            total_filters = num_filters * 4
            self.mod1 = _InceptionModule1D(in_channels, num_filters)
            self.mod2 = _InceptionModule1D(total_filters, num_filters)
            self.mod3 = _InceptionModule1D(total_filters, num_filters)
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, total_filters, kernel_size=1, bias=False),
                nn.BatchNorm1d(total_filters),
            ) if in_channels != total_filters else nn.Identity()
            self.relu = nn.ReLU()

        def forward(self, x):
            res = self.shortcut(x)
            out = self.mod3(self.mod2(self.mod1(x)))
            target_len = min(out.size(2), res.size(2))
            return self.relu(out[:, :, :target_len] + res[:, :, :target_len])

    class InceptionTimeLocal(nn.Module):
        def __init__(self, in_channels=45, num_classes=19, num_filters=32):
            super().__init__()
            self.block1 = _InceptionBlock1D(in_channels, num_filters)
            self.block2 = _InceptionBlock1D(num_filters * 4, num_filters)
            self.gap = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Linear(num_filters * 4, num_classes)

        def forward(self, x):
            x = x.transpose(1, 2)
            out = self.block2(self.block1(x))
            return self.fc(self.gap(out).squeeze(-1))

    class _PositionalEncoding(nn.Module):
        def __init__(self, d_model, max_len=200):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x):
            return x + self.pe[:, : x.size(1)]

    class TSTLocal(nn.Module):
        def __init__(self, input_dim=45, num_classes=19, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1):
            super().__init__()
            self.input_projection = nn.Linear(input_dim, d_model)
            self.pos_encoder = _PositionalEncoding(d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=dropout, batch_first=True,
            )
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.fc = nn.Sequential(
                nn.Linear(d_model, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            out = self.transformer_encoder(self.pos_encoder(self.input_projection(x)))
            return self.fc(out.mean(dim=1))

    class _ColabInceptionBlock(nn.Module):
        def __init__(self, in_channels, nb_filters=32):
            super().__init__()
            self.bottleneck = nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False)
            self.conv1 = nn.Conv1d(nb_filters, nb_filters, kernel_size=9, padding=4, bias=False)
            self.conv2 = nn.Conv1d(nb_filters, nb_filters, kernel_size=19, padding=9, bias=False)
            self.conv3 = nn.Conv1d(nb_filters, nb_filters, kernel_size=39, padding=19, bias=False)
            self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
            self.conv_pool = nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm1d(nb_filters * 4)
            self.relu = nn.ReLU()

        def forward(self, x):
            b = self.bottleneck(x)
            out = torch.cat([self.conv1(b), self.conv2(b), self.conv3(b), self.conv_pool(self.maxpool(x))], dim=1)
            return self.relu(self.bn(out))

    class InceptionTimeColab(nn.Module):
        def __init__(self, in_channels=45, num_classes=19, nb_filters=32):
            super().__init__()
            out_ch = nb_filters * 4
            self.blocks = nn.ModuleList([
                _ColabInceptionBlock(in_channels if i == 0 else out_ch, nb_filters) for i in range(6)
            ])
            self.shortcut1 = nn.Sequential(nn.Conv1d(in_channels, out_ch, kernel_size=1, bias=False), nn.BatchNorm1d(out_ch))
            self.shortcut2 = nn.Sequential(nn.Conv1d(out_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm1d(out_ch))
            self.relu = nn.ReLU()
            self.gap = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Linear(out_ch, num_classes)

        def forward(self, x):
            x = x.transpose(1, 2)
            out = self.blocks[2](self.blocks[1](self.blocks[0](x)))
            out = self.relu(out + self.shortcut1(x))
            out2 = self.blocks[5](self.blocks[4](self.blocks[3](out)))
            out = self.relu(out2 + self.shortcut2(out))
            return self.fc(self.gap(out).squeeze(-1))

    class TSTColab(nn.Module):
        def __init__(self, in_channels=45, seq_len=125, num_classes=19, d_model=64, nhead=4, num_layers=2, dropout=0.1):
            super().__init__()
            self.input_proj = nn.Linear(in_channels, d_model)
            self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
            self.dropout = nn.Dropout(dropout)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=dropout, batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(d_model)
            self.fc = nn.Linear(d_model, num_classes)

        def forward(self, x):
            x = self.dropout(self.input_proj(x) + self.pos_embedding)
            x = self.norm(self.encoder(x).mean(dim=1))
            return self.fc(x)


def _load_torch_model(ckpt_path: Path, model_kind: str):
    if torch is None or not ckpt_path.exists():
        return None
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    keys = set(state.keys())
    if model_kind == "inception":
        model = InceptionTimeColab() if any(k.startswith("blocks.") for k in keys) else InceptionTimeLocal()
    else:
        model = TSTColab() if "input_proj.weight" in keys else TSTLocal()
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# ==============================================================================
# 3. NẠP ARTIFACT & DỮ LIỆU
# ==============================================================================
def load_all_artifacts():
    models_dir = ROOT / "models"
    artifacts = {"errors": []}

    if joblib is not None:
        for key, filename in [
            ("scaler", "scaler.joblib"),
            ("svm_baseline", "svm_baseline.joblib"),
            ("svm_umap", "svm_umap.joblib"),
            ("umap_reducer", "umap_reducer.joblib"),
            ("umap_2d", "umap_2d.joblib"),
        ]:
            path = models_dir / filename
            if path.exists():
                try:
                    artifacts[key] = joblib.load(path)
                except Exception as exc:
                    artifacts["errors"].append(f"Không nạp được {filename}: {exc}")
            else:
                artifacts["errors"].append(f"Thiếu tệp mô hình: models/{filename}")

    cs_path = models_dir / "channel_scaler.npz"
    if cs_path.exists():
        cs = np.load(cs_path)
        artifacts["channel_mean"] = cs["mean"].astype(np.float32)
        artifacts["channel_std"] = cs["std"].astype(np.float32)
    else:
        artifacts["errors"].append("Thiếu tệp chuẩn hóa kênh: models/channel_scaler.npz")

    if torch is not None:
        for key, filename, kind in [
            ("inception_time", "inception_time.pt", "inception"),
            ("transformer_tst", "transformer_tst.pt", "tst"),
        ]:
            path = models_dir / filename
            if path.exists():
                try:
                    artifacts[key] = _load_torch_model(path, kind)
                except Exception as exc:
                    artifacts["errors"].append(f"Không nạp được {filename}: {exc}")
            else:
                artifacts["errors"].append(f"Thiếu checkpoint PyTorch: models/{filename}")
    else:
        artifacts["errors"].append("Chưa cài đặt PyTorch.")

    comp_path = ROOT / "reports" / "model_comparison.json"
    if comp_path.exists():
        try:
            artifacts["benchmark"] = json.loads(comp_path.read_text(encoding="utf-8"))
        except Exception:
            artifacts["benchmark"] = None

    return artifacts


def load_cached_dataset():
    cache_path = ROOT / "data" / "processed" / "dsads_cache.npz"
    if not cache_path.exists():
        return None
    data = np.load(cache_path)
    return {"X": data["X"], "y": data["y"], "subjects": data["subjects"]}


# ==============================================================================
# 4. TIỀN XỬ LÝ & SUY LUẬN
# ==============================================================================
def extract_features_315d(sample_125x45: np.ndarray) -> np.ndarray:
    """Dùng chung src.features.extract_features (ddof=0) + nan_to_num như notebook mới nhất."""
    feats = extract_features(sample_125x45[np.newaxis, ...].astype(np.float32))
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def validate_uploaded_sample(uploaded_file) -> tuple[np.ndarray | None, str | None]:
    try:
        raw_bytes = uploaded_file.getvalue().decode("utf-8")
        arr = np.loadtxt(io.StringIO(raw_bytes), delimiter=",", dtype=np.float32)
    except Exception as exc:
        return None, f"Không đọc được tệp CSV/TXT (cần 125 dòng × 45 cột phân tách dấu phẩy): {exc}"
    if arr.shape != (125, 45):
        return None, f"Kích thước không hợp lệ: {arr.shape}. Yêu cầu đúng (125, 45)."
    if not np.all(np.isfinite(arr)):
        return None, "Tệp chứa giá trị NaN hoặc Inf — không thể suy luận."
    return arr, None


def _predict_svm(model, X_input: np.ndarray, model_label: str) -> dict:
    t0 = time.perf_counter()
    pred_cls = int(model.predict(X_input)[0])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_input)[0]
        score_text = f"{float(probs[pred_cls]) * 100:.1f}% (Platt prob)"
        bar_ratio = float(np.clip(probs[pred_cls], 0.0, 1.0))
        top5 = [(int(i), float(probs[i])) for i in np.argsort(probs)[::-1][:5]]
        metric_kind = "Xác suất hiệu chỉnh"
    else:
        scores = np.asarray(model.decision_function(X_input)[0], dtype=np.float64)
        order = np.argsort(scores)[::-1]
        top1, top2 = float(scores[order[0]]), float(scores[order[1]])
        margin = top1 - top2
        score_text = f"Margin +{margin:.2f} (score {top1:.2f})"
        # Quy đổi margin sang thang [0, 1] chỉ để hiển thị thanh trực quan (ghi rõ không phải xác suất)
        bar_ratio = float(np.clip(margin / 2.0, 0.05, 1.0))
        top5 = [(int(i), float(scores[i])) for i in order[:5]]
        metric_kind = "Điểm decision_function (không phải xác suất)"
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model": model_label,
        "pred_cls": pred_cls,
        "pred_name": ACTIVITY_NAMES.get(pred_cls, f"Lớp {pred_cls}"),
        "score_text": score_text,
        "bar_ratio": bar_ratio,
        "metric_kind": metric_kind,
        "top5": top5,
        "latency_ms": latency_ms,
    }


def _predict_torch(model, sample_norm: np.ndarray, model_label: str) -> dict:
    t0 = time.perf_counter()
    with torch.no_grad():
        tensor_in = torch.from_numpy(sample_norm[np.newaxis, ...].astype(np.float32))
        probs = torch.softmax(model(tensor_in), dim=-1)[0].cpu().numpy()
    pred_cls = int(np.argmax(probs))
    order = np.argsort(probs)[::-1][:5]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model": model_label,
        "pred_cls": pred_cls,
        "pred_name": ACTIVITY_NAMES.get(pred_cls, f"Lớp {pred_cls}"),
        "score_text": f"{float(probs[pred_cls]) * 100:.1f}% (Softmax)",
        "bar_ratio": float(np.clip(probs[pred_cls], 0.0, 1.0)),
        "metric_kind": "Xác suất Softmax",
        "top5": [(int(i), float(probs[i])) for i in order],
        "latency_ms": latency_ms,
    }


def run_inference(sample_125x45: np.ndarray, artifacts: dict, selected_models: list[str]) -> tuple[list[dict], np.ndarray | None]:
    results = []
    feats_scaled = None

    need_ml = any(m in selected_models for m in ("SVM Baseline", "UMAP (20D) + SVM")) or ("umap_2d" in artifacts)
    if need_ml and "scaler" in artifacts:
        feats_315 = extract_features_315d(sample_125x45)
        feats_scaled = artifacts["scaler"].transform(feats_315)

    if "SVM Baseline" in selected_models and feats_scaled is not None and "svm_baseline" in artifacts:
        results.append(_predict_svm(artifacts["svm_baseline"], feats_scaled, "SVM Baseline (315D)"))

    if "UMAP (20D) + SVM" in selected_models and feats_scaled is not None and "umap_reducer" in artifacts and "svm_umap" in artifacts:
        t_u = time.perf_counter()
        feats_umap = artifacts["umap_reducer"].transform(feats_scaled)
        umap_ms = (time.perf_counter() - t_u) * 1000.0
        res = _predict_svm(artifacts["svm_umap"], feats_umap, "UMAP (20D) + SVM")
        res["latency_ms"] += umap_ms
        results.append(res)

    need_dl = any(m in selected_models for m in ("InceptionTime (1D CNN)", "Time Series Transformer (TST)"))
    if need_dl and "channel_mean" in artifacts and "channel_std" in artifacts:
        sample_norm = (sample_125x45 - artifacts["channel_mean"][0]) / artifacts["channel_std"][0]
        if "InceptionTime (1D CNN)" in selected_models and "inception_time" in artifacts:
            results.append(_predict_torch(artifacts["inception_time"], sample_norm, "InceptionTime (1D CNN)"))
        if "Time Series Transformer (TST)" in selected_models and "transformer_tst" in artifacts:
            results.append(_predict_torch(artifacts["transformer_tst"], sample_norm, "Time Series Transformer (TST)"))

    pos_2d = None
    if feats_scaled is not None and "umap_2d" in artifacts:
        pos_2d = artifacts["umap_2d"].transform(feats_scaled)[0]

    return results, pos_2d


# ==============================================================================
# 5. BIỂU ĐỒ TRỰC QUAN (SÓNG CẢM BIẾN & UMAP 2D TẬP TRUNG)
# ==============================================================================
def plot_sensor_waveform(sample_125x45: np.ndarray, pos_name: str, sensor_name: str):
    """Vẽ biểu đồ 3 trục X, Y, Z gọn đẹp bằng Matplotlib."""
    base_ch = BODY_POSITIONS[pos_name]
    offset, axis_labels = SENSOR_TYPES[sensor_name]
    ch_indices = [base_ch + offset + i for i in range(3)]
    t = np.arange(125) / 25.0

    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=120)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i in range(3):
        ax.plot(t, sample_125x45[:, ch_indices[i]], label=axis_labels[i], color=colors[i], linewidth=1.8)

    ax.set_title(f"{pos_name} — {sensor_name}", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Thời gian (giây — 25 Hz)")
    ax.set_ylabel("Giá trị đo")
    ax.grid(alpha=0.28, linestyle="--")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5, ncol=3)
    fig.tight_layout()
    return fig


def plot_focused_umap_2d(
    umap_model,
    train_y: np.ndarray,
    sample_pos: np.ndarray,
    true_label: int | None,
    focus_classes: list[int] | None = None,
):
    """Vẽ UMAP 2D tập trung: làm mờ các lớp nền, tô màu đậm các lớp liên quan + sao đỏ mẫu đang xét."""
    emb = umap_model.embedding_
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=120)

    if focus_classes:
        focus_set = set(focus_classes)
        if true_label is not None:
            focus_set.add(true_label)
        bg_mask = ~np.isin(train_y, list(focus_set))
        ax.scatter(
            emb[bg_mask, 0],
            emb[bg_mask, 1],
            s=7,
            alpha=0.14,
            color="#9e9e9e",
            label="Các hoạt động khác (nền)",
            edgecolors="none",
        )
        palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf", "#e377c2"]
        for i, cls_idx in enumerate(sorted(focus_set)):
            mask = train_y == cls_idx
            ax.scatter(
                emb[mask, 0],
                emb[mask, 1],
                s=18,
                alpha=0.72,
                color=palette[i % len(palette)],
                label=ACTIVITY_NAMES[cls_idx],
                edgecolors="none",
            )
    else:
        cmap = plt.get_cmap("tab20", 19)
        for cls_idx in range(19):
            mask = train_y == cls_idx
            ax.scatter(emb[mask, 0], emb[mask, 1], s=8, alpha=0.35, color=cmap(cls_idx), label=f"a{cls_idx + 1:02d}", edgecolors="none")

    marker_label = (
        f"Mẫu đang xét (thực: a{true_label + 1:02d})"
        if true_label is not None
        else "Mẫu đang xét (upload)"
    )
    ax.scatter(
        [sample_pos[0]],
        [sample_pos[1]],
        s=300,
        marker="*",
        color="#d62728",
        edgecolors="black",
        linewidths=1.3,
        zorder=10,
        label=marker_label,
    )
    ax.set_title("Bản đồ UMAP 2D tập trung (fit trên Train p1–p5, chiếu mẫu mới)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    return fig


# ==============================================================================
# 6. GIAO DIỆN STREAMLIT TRỰC QUAN
# ==============================================================================
def _render_result_cards(results: list[dict], true_label: int | None):
    """Hiển thị 4 thẻ kết quả mô hình trực quan (badge Đúng/Sai + thanh tin cậy)."""
    for r in results:
        is_match = (true_label is not None) and (r["pred_cls"] == true_label)
        if true_label is None:
            badge = "🔵 Dự đoán"
        elif is_match:
            badge = "✅ ĐÚNG"
        else:
            badge = "❌ NHẦM"

        with st.container(border=True):
            c_top1, c_top2 = st.columns([3, 1.3])
            with c_top1:
                st.markdown(f"**{r['model']}** · `{r['latency_ms']:.1f} ms`")
            with c_top2:
                st.markdown(f"<div style='text-align:right; font-weight:700;'>{badge}</div>", unsafe_allow_html=True)

            st.markdown(f"#### {r['pred_name']}")
            st.progress(r["bar_ratio"], text=r["score_text"])


def run_streamlit_app():
    if st is None:
        print("Vui lòng cài đặt Streamlit: pip install streamlit")
        return

    st.set_page_config(
        page_title="DSADS HAR — Demo Thực Tế",
        page_icon="🏃",
        layout="wide",
    )

    @st.cache_resource(show_spinner="Đang nạp các mô hình đã huấn luyện...")
    def get_artifacts():
        return load_all_artifacts()

    @st.cache_resource(show_spinner="Đang nạp cache dữ liệu DSADS...")
    def get_dataset():
        return load_cached_dataset()

    artifacts = get_artifacts()
    dataset = get_dataset()
    all_models = [
        "SVM Baseline",
        "UMAP (20D) + SVM",
        "InceptionTime (1D CNN)",
        "Time Series Transformer (TST)",
    ]

    st.title("🏃 Demo Nhận diện Hoạt động Con người (DSADS)")
    st.caption(
        "So sánh trực tiếp **SVM (315D)**, **UMAP + SVM**, **InceptionTime (CNN 1D)** và **TST (Transformer)** "
        "trên dữ liệu người chưa từng thấy lúc huấn luyện (`Test: p7–p8`)."
    )

    if artifacts["errors"]:
        with st.expander("⚠️ Cảnh báo trạng thái nạp artifact", expanded=False):
            for err in artifacts["errors"]:
                st.warning(err)

    tab_story, tab_custom, tab_bench = st.tabs([
        "🎯 Demo 4 Kịch bản Thực tế",
        "🔬 Tự chọn mẫu / Tải tệp (.txt)",
        "📋 Bảng Kết quả Tổng hợp",
    ])

    # ==========================================================================
    # TAB 1: DEMO 4 KỊCH BẢN THỰC TẾ (TRỌNG TÂM TRÌNH BÀY)
    # ==========================================================================
    with tab_story:
        if dataset is None:
            st.error("Thiếu `data/processed/dsads_cache.npz`.")
        else:
            if "active_scenario_id" not in st.session_state:
                st.session_state["active_scenario_id"] = PRACTICAL_SCENARIOS[0]["id"]

            st.markdown("##### Chọn nhanh 1 tình huống nhận diện thực tế:")
            cols = st.columns(4)
            for col, sc in zip(cols, PRACTICAL_SCENARIOS):
                is_active = st.session_state["active_scenario_id"] == sc["id"]
                with col:
                    btn_type = "primary" if is_active else "secondary"
                    if st.button(
                        f"{sc['icon']} {sc['title']}\n\n{sc['subtitle']}",
                        key=f"sc_btn_{sc['id']}",
                        use_container_width=True,
                        type=btn_type,
                    ):
                        st.session_state["active_scenario_id"] = sc["id"]
                        st.rerun()

            active_sc = next(s for s in PRACTICAL_SCENARIOS if s["id"] == st.session_state["active_scenario_id"])
            idx = active_sc["sample_idx"]
            sample_data = dataset["X"][idx]
            true_label = int(dataset["y"][idx])
            subj_id = int(dataset["subjects"][idx])

            st.info(
                f"{active_sc['icon']} **{active_sc['title']}** — "
                f"Nhãn thực tế: **`{ACTIVITY_NAMES[true_label]}`** (Người `p{subj_id}`, mẫu `#{idx}`)  \n"
                f"{active_sc['story']}"
            )

            results, pos_2d = run_inference(sample_data, artifacts, all_models)
            n_correct = sum(1 for r in results if r["pred_cls"] == true_label)

            c_left, c_right = st.columns([1.05, 1.0])
            with c_left:
                st.subheader("📈 Tín hiệu cảm biến 5 giây (25 Hz)")
                c_p, c_s = st.columns(2)
                with c_p:
                    pos_name = st.selectbox("Vị trí:", list(BODY_POSITIONS.keys()), key="sc_pos")
                with c_s:
                    sensor_name = st.selectbox("Cảm biến:", list(SENSOR_TYPES.keys()), key="sc_sensor")

                fig_wave = plot_sensor_waveform(sample_data, pos_name, sensor_name)
                st.pyplot(fig_wave, use_container_width=True)
                plt.close(fig_wave)

                # Bản đồ UMAP 2D tập trung ngay bên dưới sóng để người xem nhìn trọn 1 màn hình
                if "umap_2d" in artifacts and pos_2d is not None:
                    train_y = dataset["y"][np.isin(dataset["subjects"], [1, 2, 3, 4, 5])]
                    focus = list(active_sc["focus_classes"]) + [r["pred_cls"] for r in results]
                    fig_u = plot_focused_umap_2d(artifacts["umap_2d"], train_y, pos_2d, true_label, focus_classes=focus)
                    st.pyplot(fig_u, use_container_width=True)
                    plt.close(fig_u)
                    st.caption(
                        "UMAP 2D chỉ dùng để trực quan hóa (khác UMAP 20D phân loại); "
                        "chỉ fit trên tập Train (p1–p5), mẫu Test được chiếu mới bằng `transform()`."
                    )

            with c_right:
                st.subheader(f"🤖 So sánh 4 Mô hình ({n_correct}/{len(results)} đúng)")
                _render_result_cards(results, true_label)
                st.caption(
                    "**Cách tính độ tin cậy:** InceptionTime và TST dùng xác suất `Softmax(logits)`. "
                    "SVM Baseline và UMAP+SVM dùng khoảng cách biên `decision_function` (`margin = top1 - top2`) "
                    "— **không phải xác suất đã hiệu chỉnh**."
                )

    # ==========================================================================
    # TAB 2: TỰ CHỌN MẪU BẤT KỲ HOẶC TẢI TỆP (.TXT / .CSV)
    # ==========================================================================
    with tab_custom:
        c_src, c_mod = st.columns([1.2, 1.0])
        with c_src:
            source_mode = st.radio(
                "Nguồn dữ liệu:",
                ["Chọn mẫu từ tập Test (p7–p8)", "Tải lên tệp cảm biến (.txt / .csv)"],
                horizontal=True,
            )
        with c_mod:
            chosen_models = st.multiselect("Mô hình suy luận:", options=all_models, default=all_models)

        custom_sample = None
        custom_true = None

        if source_mode == "Chọn mẫu từ tập Test (p7–p8)":
            if dataset is not None:
                test_indices = np.where(np.isin(dataset["subjects"], [7, 8]))[0]
                f1, f2, f3 = st.columns([1.3, 0.8, 1.5])
                with f1:
                    act_f = st.selectbox("Hoạt động:", ["Tất cả 19 hoạt động"] + ACTIVITY_LIST)
                with f2:
                    subj_f = st.selectbox("Người:", ["p7 & p8", "p7", "p8"])

                filtered = test_indices
                if act_f != "Tất cả 19 hoạt động":
                    filtered = filtered[dataset["y"][filtered] == ACTIVITY_LIST.index(act_f)]
                if subj_f != "p7 & p8":
                    filtered = filtered[dataset["subjects"][filtered] == int(subj_f[1:])]

                with f3:
                    sel_idx = st.selectbox(
                        f"Mẫu ({len(filtered)} mẫu):",
                        options=filtered.tolist(),
                        format_func=lambda i: f"#{i} | p{int(dataset['subjects'][i])} | {ACTIVITY_NAMES[int(dataset['y'][i])]}",
                    )
                custom_sample = dataset["X"][sel_idx]
                custom_true = int(dataset["y"][sel_idx])

                buf = io.StringIO()
                np.savetxt(buf, custom_sample, delimiter=",", fmt="%.6f")
                st.download_button(
                    "⬇️ Tải mẫu này dạng .txt (125×45) để thử chức năng Upload",
                    data=buf.getvalue(),
                    file_name=f"dsads_{sel_idx}_a{custom_true + 1:02d}_p{int(dataset['subjects'][sel_idx])}.txt",
                    mime="text/plain",
                )
        else:
            st.caption("Định dạng chuẩn UCI DSADS: 125 dòng × 45 cột, phân tách dấu phẩy, không có dòng tiêu đề.")
            up = st.file_uploader("Chọn tệp `.txt` hoặc `.csv`:", type=["txt", "csv"])
            if up is not None:
                custom_sample, err = validate_uploaded_sample(up)
                if err:
                    st.error(err)
                else:
                    st.success(f"Đã kiểm tra hợp lệ `{up.name}` (shape 125 × 45, không có NaN/Inf).")

        if custom_sample is not None and chosen_models:
            c_res, c_pos = run_inference(custom_sample, artifacts, chosen_models)
            col_a, col_b = st.columns([1.0, 1.0])
            with col_a:
                fig_w2 = plot_sensor_waveform(custom_sample, "Thân người (Torso — T)", "Gia tốc kế (Acc — m/s²)")
                st.pyplot(fig_w2, use_container_width=True)
                plt.close(fig_w2)
            with col_b:
                if custom_true is not None:
                    st.info(f"🎯 Nhãn thực tế: **`{ACTIVITY_NAMES[custom_true]}`**")
                _render_result_cards(c_res, custom_true)

    # ==========================================================================
    # TAB 3: BẢNG KẾT QUẢ THỰC NGHIỆM TỔNG HỢP
    # ==========================================================================
    with tab_bench:
        st.subheader("📋 Bảng Tổng hợp Hiệu năng Đã Xác Minh (Subject-Holdout)")
        bench = artifacts.get("benchmark")
        if bench:
            rows = []
            for key in ("svm_baseline", "svm_umap", "inception_time", "transformer_tst"):
                if key not in bench:
                    continue
                item = bench[key]
                comp = (
                    f"{item['support_vectors']:,} SVs"
                    if "support_vectors" in item
                    else f"{item['trainable_params']:,} params"
                )
                rows.append({
                    "Pipeline": item["name"],
                    "Đầu vào": item["features"],
                    "Độ phức tạp": comp,
                    "Val Acc (p6)": f"{item['val_accuracy'] * 100:.2f}%",
                    "Val Macro-F1": f"{item['val_macro_f1']:.4f}",
                    "Test Acc (p7–p8)": f"{item['test_accuracy'] * 100:.2f}%",
                    "Test Macro-F1": f"{item['test_macro_f1']:.4f}",
                    "Train Time (s)": item["train_time_seconds"],
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption("Nguồn số liệu: `reports/model_comparison.json` (đo trực tiếp từ checkpoint đã lưu trong `models/`).")
        else:
            st.info("Không tìm thấy `reports/model_comparison.json`.")


def run_cli_smoke_test():
    artifacts = load_all_artifacts()
    dataset = load_cached_dataset()
    all_models = [
        "SVM Baseline",
        "UMAP (20D) + SVM",
        "InceptionTime (1D CNN)",
        "Time Series Transformer (TST)",
    ]
    print("=== DSADS Demo CLI Smoke Test (4 Practical Scenarios) ===")
    print("Errors:", artifacts["errors"] or "None")
    if dataset is None:
        print("Thiếu dsads_cache.npz")
        return
    for sc in PRACTICAL_SCENARIOS:
        idx = sc["sample_idx"]
        sample = dataset["X"][idx]
        true_y = int(dataset["y"][idx])
        results, pos_2d = run_inference(sample, artifacts, all_models)
        print(f"\n[{sc['title']}] Sample #{idx} (p{dataset['subjects'][idx]}) | Ground Truth: {ACTIVITY_NAMES[true_y]}")
        for r in results:
            ok = "OK" if r["pred_cls"] == true_y else "MISS"
            print(f"  - {r['model']:30s} -> {r['pred_name']:32s} | {r['score_text']:28s} | {r['latency_ms']:6.2f} ms [{ok}]")
        if pos_2d is not None:
            print(f"  - UMAP 2D: ({pos_2d[0]:.3f}, {pos_2d[1]:.3f})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        run_cli_smoke_test()
    else:
        run_streamlit_app()
