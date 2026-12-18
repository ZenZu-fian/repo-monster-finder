"""Deteksi monster R.E.P.O.: satu kotak (lokasi) + 3 tebakan monster teratas.

- Lokasi: Grounding DINO dengan satu prompt berisi semua monster (bagian 8 notebooks/REPO_GroundingDINO.ipynb).
- Nama: Grounding DINO itu sendiri (eksperimen 1-2), atau fitur DINOv2-small + regresi logistik pada potongan kotak
  (eksperimen 3, notebooks/REPO_Eksperimen3_DINO_DINOv2.ipynb).
Model: IDEA-Research/grounding-dino-tiny (Apache-2.0) atau bobot hasil fine-tuning proyek ini; facebook/dinov2-small (Apache-2.0).
"""
import json
import os
import time

import numpy as np

BASE_ID = "IDEA-Research/grounding-dino-tiny"
SPECIAL_TOKENS = [101, 102, 1012, 1029]          # [CLS] [SEP] . ?
# Area HUD R.E.P.O. (proporsi lebar/tinggi layar) yang diabaikan, sama dengan saat pelabelan
IGNORE_ZONES = {
    "hp_stamina": (0.00, 0.00, 0.24, 0.22),
    "uang_barang": (0.80, 0.00, 1.00, 0.24),
    "admin_menu": (0.88, 0.37, 1.00, 0.46),
    "senter": (0.10, 0.78, 0.28, 1.00),
}
ZONE_MAX_FRACTION = 0.5
CROP_PAD, CROP_SIZE = 0.10, 240                   # sama dengan pembuatan crop untuk melatih classifier nama


def load_monsters(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    monsters = data["monsters"]
    queries = [m["query"].strip().lower() for m in monsters]
    if len(set(queries)) != len(queries):
        raise ValueError("Ada dua monster dengan query yang sama di monsters.json")
    if any(("." in q or "?" in q) for q in queries):
        raise ValueError("Query di monsters.json tidak boleh mengandung titik atau tanda tanya")
    return monsters


def zone_fraction(box, W, H):
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    best = 0.0
    for zx0, zy0, zx1, zy1 in IGNORE_ZONES.values():
        ix = max(0.0, min(box[2], zx1 * W) - max(box[0], zx0 * W))
        iy = max(0.0, min(box[3], zy1 * H) - max(box[1], zy0 * H))
        best = max(best, ix * iy / area)
    return best


def square_crop(img, b, pad=CROP_PAD, size=CROP_SIZE):
    """Potong kotak + padding, lalu jadikan persegi (tepi hitam) seperti data latih classifier nama."""
    from PIL import Image
    x0, y0, x1, y1 = b
    w, h = x1 - x0, y1 - y0
    W, H = img.size
    box = (round(max(0, x0 - pad * w)), round(max(0, y0 - pad * h)), round(min(W, x1 + pad * w)), round(min(H, y1 + pad * h)))
    c = img.crop(box)
    s = size / max(c.size)
    c = c.resize((max(1, round(c.width * s)), max(1, round(c.height * s))), Image.BICUBIC)
    out = Image.new("RGB", (size, size))
    out.paste(c, ((size - c.width) // 2, (size - c.height) // 2))
    return out


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(union, 1e-6)


class MonsterDetector:
    def __init__(self, monsters, model_path=None, classifier_path=None, namer="auto", device=None,
                 short_edge=576, long_edge=1024):
        import torch
        from transformers import AutoProcessor, GroundingDinoForObjectDetection

        self.torch = torch
        self.monsters = monsters
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_ft = bool(model_path) and os.path.exists(os.path.join(model_path, "config.json"))
        self.model_name = f"fine-tune ({os.path.basename(os.path.normpath(model_path))})" if use_ft else "zero-shot"
        self.processor = AutoProcessor.from_pretrained(BASE_ID)
        self.model = GroundingDinoForObjectDetection.from_pretrained(model_path if use_ft else BASE_ID)
        self.model = self.model.to(self.device).eval()
        self.prompt = ". ".join(m["query"].strip().lower() for m in monsters) + "."
        self.img_kw = {"size": {"shortest_edge": short_edge, "longest_edge": long_edge}}

        # penebak nama: "dinov2" (eksperimen 3), "gdino" (eksperimen 1-2), atau "auto" (DINOv2 bila file head ada)
        has_cls = bool(classifier_path) and os.path.exists(classifier_path)
        if namer == "dinov2" and not has_cls:
            raise FileNotFoundError(f"Classifier DINOv2 tidak ditemukan: {classifier_path}")
        self.classifier = None
        if namer in ("dinov2", "auto") and has_cls:
            self._load_classifier(classifier_path)
        self.namer_name = "DINOv2-small" if self.classifier is not None else "Grounding DINO"

    def _load_classifier(self, path):
        from transformers import AutoModel
        h = np.load(path, allow_pickle=False)
        by_key = {m["key"]: m for m in self.monsters}
        classes = [str(c) for c in h["classes"]]
        missing = [c for c in classes if c not in by_key]
        if missing:
            raise ValueError(f"Kelas classifier tidak ada di monsters.json: {missing}")
        self.cls_monsters = [by_key[c] for c in classes]
        self.head = {k: h[k].astype(np.float32) for k in ["mean", "std", "coef", "intercept", "img_mean", "img_std"]}
        self.cls_input = int(h["input"])
        self.classifier = AutoModel.from_pretrained(str(h["model_id"])).to(self.device).eval()

    def _classify(self, crop):
        """Probabilitas tiap kelas untuk satu crop (sama dengan notebook eksperimen 3)."""
        from PIL import Image
        torch = self.torch
        a = np.asarray(crop.convert("RGB").resize((self.cls_input, self.cls_input), Image.BICUBIC), dtype=np.float32) / 255.0
        a = (a - self.head["img_mean"]) / self.head["img_std"]
        x = torch.from_numpy(a.transpose(2, 0, 1)[None].astype(np.float32)).to(self.device)
        with torch.no_grad():
            hs = self.classifier(pixel_values=x).last_hidden_state.float()
            f = torch.cat([hs[:, 0], hs[:, 1:].mean(1)], 1).cpu().numpy()[0]
        z = (f - self.head["mean"]) / self.head["std"]
        logit = self.head["coef"] @ z + self.head["intercept"]
        e = np.exp(logit - logit.max())
        return e / e.sum()

    def detect(self, img, k=3):
        """img: PIL.Image RGB.
        Hasil: (hasil, waktu inferensi detik). hasil = None bila tidak ada kotak yang valid, atau
        {"box": [x0, y0, x1, y1], "score": confidence #1, "top3": [{"monster": dict, "score": float}, ...]}
        yaitu SATU lokasi dengan k tebakan monster teratas untuk lokasi itu."""
        torch = self.torch
        t0 = time.time()
        W, H = img.size
        with torch.no_grad():
            inputs = self.processor(images=img, text=self.prompt, return_tensors="pt", **self.img_kw).to(self.device)
            out = self.model(**inputs)
        ids = inputs["input_ids"][0].cpu().numpy()
        delim = np.isin(ids, SPECIAL_TOKENS) | (ids == 0)
        group = np.cumsum(delim) * (~delim)
        gids = [g for g in np.unique(group) if g > 0]
        if len(gids) != len(self.monsters):
            raise RuntimeError(f"Prompt terpotong: {len(gids)} dari {len(self.monsters)} monster terbaca")
        prob = out.logits[0].sigmoid().float().cpu().numpy()[:, :len(ids)]
        per = np.stack([prob[:, group == g].max(1) for g in gids], 1)       # (jumlah kotak, jumlah monster)
        cx, cy, w, h = out.pred_boxes[0].float().cpu().numpy().T
        boxes = np.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], 1)
        boxes = boxes.clip(0, [W, H, W, H])
        valid = np.array([(b[2] - b[0] >= 4 and b[3] - b[1] >= 4 and (b[2] - b[0]) * (b[3] - b[1]) <= 0.9 * W * H
                           and zone_fraction(b, W, H) < ZONE_MAX_FRACTION) for b in boxes])
        if not valid.any():
            return None, time.time() - t0
        best = per.max(1)
        best[~valid] = -1
        i = int(best.argmax())
        same = valid & np.array([_iou(b, boxes[i]) >= 0.5 for b in boxes])
        same[i] = True
        mon = per[same].max(0)                                              # skor tiap monster di lokasi ini
        top = np.argsort(-mon)[:k]
        res = {"box": [float(v) for v in boxes[i]], "score": float(mon[top[0]]),
               "top3": [{"monster": self.monsters[int(j)], "score": float(mon[j])} for j in top]}
        if self.classifier is not None:
            # nama dari DINOv2 + regresi logistik; confidence kotak (score) tetap dari Grounding DINO
            p = self._classify(square_crop(img, res["box"]))
            res["top3"] = [{"monster": self.cls_monsters[int(j)], "score": float(p[j])} for j in np.argsort(-p)[:k]]
        return res, time.time() - t0
