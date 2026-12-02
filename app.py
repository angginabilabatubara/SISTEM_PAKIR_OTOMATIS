from flask import (
    Flask, render_template, request,
    send_from_directory, jsonify,
    redirect, url_for, flash
)

from werkzeug.utils import secure_filename
from ultralytics import YOLO
from datetime import datetime
from threading import Lock

import easyocr
import cv2
import numpy as np
import sqlite3
import os
import uuid
import re
import math


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY", "smart-parking-local-demo"
)

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

FOLDER_UPLOAD = os.path.join(
    BASE_DIR, "captures"
)

FOLDER_DATABASE = os.path.join(
    BASE_DIR, "database"
)

os.makedirs(FOLDER_UPLOAD, exist_ok=True)
os.makedirs(FOLDER_DATABASE, exist_ok=True)

DATABASE = os.path.join(
    FOLDER_DATABASE, "parkir.db"
)

app.config["UPLOAD_FOLDER"] = FOLDER_UPLOAD
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

model_lock = Lock()

# Tarif parkir per jam

TARIF_MOTOR = 2000
TARIF_MOBIL = 5000


# ==========================================
# 2. MEMUAT MODEL YOLO DAN EASYOCR
# ==========================================

print("Memuat model kendaraan...")

model_kendaraan = YOLO(
    os.path.join(BASE_DIR, "yolo11n.pt")
)

print("Memuat model plat nomor...")

model_plat = YOLO(
    os.path.join(
        BASE_DIR,
        "models",
        "license-plate-finetune-v1n.pt"
    )
)

print("Memuat EasyOCR...")

reader = easyocr.Reader(
    ["en"],
    gpu=False
)

print("Semua model berhasil dimuat!")


# ==========================================
# 3. DATABASE SQLITE
# ==========================================

def koneksi_database():

    conn = sqlite3.connect(
        DATABASE,
        timeout=10
    )

    conn.row_factory = sqlite3.Row

    return conn


def buat_database():

    conn = koneksi_database()

    try:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS parkir (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plat TEXT NOT NULL,
                jenis TEXT NOT NULL,
                foto_masuk TEXT,
                foto_keluar TEXT,
                waktu_masuk TEXT NOT NULL,
                waktu_keluar TEXT,
                durasi INTEGER DEFAULT 0,
                tarif INTEGER DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'Masuk'
            )
        """)

        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS
            plat_parkir_aktif
            ON parkir(plat)
            WHERE status = 'Masuk'
        """)

        conn.commit()

    finally:

        conn.close()

    print("Database parkir siap digunakan!")


buat_database()


# ==========================================
# 4. FORMAT NOMOR PLAT
# ==========================================

def format_plat(teks):

    teks = re.sub(
        r"[^A-Z0-9]",
        "",
        teks.upper()
    )

    cocok = re.fullmatch(
        r"([A-Z]{1,2})([0-9]{1,4})([A-Z]{0,3})",
        teks
    )

    if not cocok:
        return None

    return " ".join(
        bagian for bagian in cocok.groups()
        if bagian
    )


# ==========================================
# 5. IMAGE PROCESSING DAN OCR
# ==========================================

def baca_nomor_plat(potongan_plat):

    if (
        potongan_plat is None
        or potongan_plat.size == 0
    ):
        return "Belum terbaca"

    gambar_besar = cv2.resize(
        potongan_plat,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    abu = cv2.cvtColor(
        gambar_besar,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    kontras = clahe.apply(abu)

    blur = cv2.GaussianBlur(
        kontras,
        (0, 0),
        3
    )

    tajam = cv2.addWeighted(
        kontras,
        1.5,
        blur,
        -0.5,
        0
    )

    tinggi_crop = max(
        1,
        int(tajam.shape[0] * 0.70)
    )

    bagian_nomor = tajam[:tinggi_crop, :]

    _, otsu = cv2.threshold(
        bagian_nomor,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    adaptif = cv2.adaptiveThreshold(
        bagian_nomor,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    daftar_gambar = [
        bagian_nomor,
        otsu,
        adaptif
    ]

    kandidat = {}

    pola = re.compile(
        r"([A-Z]{1,2})([0-9]{1,4})([A-Z]{1,3})"
    )

    for gambar_ocr in daftar_gambar:

        hasil_ocr = reader.readtext(
            gambar_ocr,
            detail=1,
            paragraph=False,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )

        if not hasil_ocr:
            continue

        teks = "".join(
            item[1] for item in hasil_ocr
        ).upper()

        teks = re.sub(
            r"[^A-Z0-9]",
            "",
            teks
        )

        cocok = pola.search(teks)

        if not cocok:
            continue

        plat = (
            f"{cocok.group(1)} "
            f"{cocok.group(2)} "
            f"{cocok.group(3)}"
        )

        confidence = sum(
            item[2] for item in hasil_ocr
        ) / len(hasil_ocr)

        if plat not in kandidat:

            kandidat[plat] = {
                "jumlah": 0,
                "nilai": 0.0
            }

        kandidat[plat]["jumlah"] += 1
        kandidat[plat]["nilai"] += confidence

        print("Kandidat OCR:", plat)

    if not kandidat:
        return "Belum terbaca"

    plat_terbaik = max(
        kandidat,
        key=lambda plat: (
            kandidat[plat]["jumlah"],
            kandidat[plat]["nilai"]
        )
    )

    return plat_terbaik


# ==========================================
# 6. DETEKSI KENDARAAN DAN PLAT
# ==========================================

def proses_deteksi(gambar):

    hasil_kendaraan = model_kendaraan.predict(
        source=gambar,
        conf=0.10,
        imgsz=960,
        classes=[2, 3],
        verbose=False
    )

    jenis = "Tidak terdeteksi"
    confidence_kendaraan = 0.0

    boxes_kendaraan = hasil_kendaraan[0].boxes

    if (
        boxes_kendaraan is not None
        and len(boxes_kendaraan) > 0
    ):

        box_terbaik = max(
            boxes_kendaraan,
            key=lambda box: float(box.conf[0])
        )

        kelas = int(box_terbaik.cls[0])

        confidence_kendaraan = float(
            box_terbaik.conf[0]
        )

        if kelas == 2:
            jenis = "Mobil"

        elif kelas == 3:
            jenis = "Motor"

    hasil_plat = model_plat.predict(
        source=gambar,
        conf=0.15,
        verbose=False
    )

    nomor_plat = "Belum terbaca"
    confidence_plat = 0.0

    tinggi, lebar = gambar.shape[:2]

    boxes_plat = hasil_plat[0].boxes

    if boxes_plat is not None:

        boxes_urut = sorted(
            boxes_plat,
            key=lambda box: float(box.conf[0]),
            reverse=True
        )

        for box in boxes_urut:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(lebar, x2)
            y2 = min(tinggi, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            potongan_plat = gambar[
                y1:y2,
                x1:x2
            ]

            hasil_baca = baca_nomor_plat(
                potongan_plat
            )

            if hasil_baca != "Belum terbaca":

                nomor_plat = hasil_baca

                confidence_plat = float(
                    box.conf[0]
                )

                break

    return {
        "jenis": jenis,
        "plat": nomor_plat,
        "confidence_kendaraan": round(
            confidence_kendaraan, 3
        ),
        "confidence_plat": round(
            confidence_plat, 3
        )
    }


# ==========================================
# 7. MENGAMBIL DATA DASHBOARD
# ==========================================

def data_dashboard():

    conn = koneksi_database()

    try:

        riwayat = conn.execute("""
            SELECT *
            FROM parkir
            ORDER BY id DESC
        """).fetchall()

        total_masuk = conn.execute("""
            SELECT COUNT(*)
            FROM parkir
        """).fetchone()[0]

        total_keluar = conn.execute("""
            SELECT COUNT(*)
            FROM parkir
            WHERE status = 'Keluar'
        """).fetchone()[0]

        sedang_parkir = conn.execute("""
            SELECT COUNT(*)
            FROM parkir
            WHERE status = 'Masuk'
        """).fetchone()[0]

        pendapatan = conn.execute("""
            SELECT COALESCE(SUM(tarif), 0)
            FROM parkir
            WHERE status = 'Keluar'
        """).fetchone()[0]

        total_motor = conn.execute("""
            SELECT COUNT(*)
            FROM parkir
            WHERE jenis = 'Motor'
            AND status = 'Masuk'
        """).fetchone()[0]

        total_mobil = conn.execute("""
            SELECT COUNT(*)
            FROM parkir
            WHERE jenis = 'Mobil'
            AND status = 'Masuk'
        """).fetchone()[0]

    finally:

        conn.close()

    return {
        "riwayat": riwayat,
        "total_masuk": total_masuk,
        "total_keluar": total_keluar,
        "sedang_parkir": sedang_parkir,
        "pendapatan": pendapatan,
        "total_motor": total_motor,
        "total_mobil": total_mobil
    }


def tampilkan_dashboard(**kwargs):

    data = data_dashboard()

    data.update(kwargs)

    return render_template(
        "index.html",
        **data
    )


# ==========================================
# 8. HALAMAN UTAMA
# ==========================================

@app.route("/")
def home():

    return tampilkan_dashboard()


# ==========================================
# 9. UPLOAD FOTO DAN WEBCAM
# ==========================================

@app.route("/deteksi", methods=["POST"])
def deteksi():

    foto = request.files.get("foto")

    if not foto or not foto.filename:

        return tampilkan_dashboard(
            pesan="Silakan pilih foto kendaraan!"
        )

    ekstensi = os.path.splitext(
        secure_filename(foto.filename)
    )[1].lower()

    if ekstensi not in [
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    ]:

        return tampilkan_dashboard(
            pesan="Format foto tidak didukung!"
        )

    nama_file = uuid.uuid4().hex + ekstensi

    lokasi = os.path.join(
        FOLDER_UPLOAD,
        nama_file
    )

    try:

        foto.save(lokasi)

        gambar = cv2.imread(lokasi)

        if gambar is None:

            os.remove(lokasi)

            return tampilkan_dashboard(
                pesan="Foto tidak dapat dibaca!"
            )

        with model_lock:

            hasil = proses_deteksi(gambar)

        return tampilkan_dashboard(
            pesan="Proses deteksi selesai!",
            gambar=nama_file,
            jenis=hasil["jenis"],
            plat=hasil["plat"],
            confidence_kendaraan=hasil[
                "confidence_kendaraan"
            ],
            confidence_plat=hasil[
                "confidence_plat"
            ]
        )

    except Exception as e:

        print("Kesalahan deteksi:", e)

        return tampilkan_dashboard(
            pesan="Terjadi kesalahan saat deteksi!"
        )


# ==========================================
# 10. API DETEKSI WEBCAM
# ==========================================

@app.route("/deteksi_webcam", methods=["POST"])
def deteksi_webcam():

    foto = request.files.get("foto")

    if not foto:

        return jsonify({
            "berhasil": False,
            "pesan": "Foto tidak ditemukan"
        }), 400

    gambar = cv2.imdecode(
        np.frombuffer(
            foto.read(),
            dtype=np.uint8
        ),
        cv2.IMREAD_COLOR
    )

    if gambar is None:

        return jsonify({
            "berhasil": False,
            "pesan": "Foto tidak dapat dibaca"
        }), 400

    try:

        with model_lock:

            hasil = proses_deteksi(gambar)

        return jsonify({
            "berhasil": True,
            **hasil
        })

    except Exception as e:

        print("Kesalahan webcam:", e)

        return jsonify({
            "berhasil": False,
            "pesan": "Deteksi gagal"
        }), 500


# ==========================================
# 11. VALIDASI FOTO
# ==========================================

def validasi_foto(nama_foto):

    if not nama_foto:
        return None

    nama_aman = secure_filename(nama_foto)

    if nama_aman != nama_foto:
        return None

    lokasi = os.path.join(
        FOLDER_UPLOAD,
        nama_aman
    )

    if not os.path.isfile(lokasi):
        return None

    return nama_aman


# ==========================================
# 12. KENDARAAN MASUK
# ==========================================

@app.route("/parkir_masuk", methods=["POST"])
def parkir_masuk():

    plat = format_plat(
        request.form.get("plat", "")
    )

    jenis = request.form.get("jenis", "")

    foto = validasi_foto(
        request.form.get("gambar", "")
    )

    if not plat:

        flash(
            "Nomor plat tidak valid!",
            "error"
        )

        return redirect(url_for("home"))

    if jenis not in ["Mobil", "Motor"]:

        flash(
            "Jenis kendaraan tidak valid!",
            "error"
        )

        return redirect(url_for("home"))

    if not foto:

        flash(
            "Foto kendaraan tidak ditemukan!",
            "error"
        )

        return redirect(url_for("home"))

    waktu_masuk = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    conn = koneksi_database()

    try:

        cursor = conn.execute("""
            INSERT INTO parkir (
                plat,
                jenis,
                foto_masuk,
                waktu_masuk,
                status
            )
            VALUES (?, ?, ?, ?, 'Masuk')
        """, (
            plat,
            jenis,
            foto,
            waktu_masuk
        ))

        id_parkir = cursor.lastrowid

        conn.commit()

    except sqlite3.IntegrityError:

        flash(
            f"Kendaraan {plat} masih berada di parkiran!",
            "error"
        )

        return redirect(url_for("home"))

    finally:

        conn.close()

    flash(
        f"Kendaraan {plat} berhasil masuk!",
        "success"
    )

    return redirect(
        url_for("home", struk=id_parkir)
    )


# ==========================================
# 13. KENDARAAN KELUAR
# ==========================================

@app.route("/parkir_keluar", methods=["POST"])
def parkir_keluar():

    plat = format_plat(
        request.form.get("plat", "")
    )

    foto = validasi_foto(
        request.form.get("gambar", "")
    )

    if not plat or not foto:

        flash(
            "Plat atau foto kendaraan tidak valid!",
            "error"
        )

        return redirect(url_for("home"))

    conn = koneksi_database()

    try:

        conn.execute("BEGIN IMMEDIATE")

        kendaraan = conn.execute("""
            SELECT *
            FROM parkir
            WHERE plat = ?
            AND status = 'Masuk'
        """, (plat,)).fetchone()

        if kendaraan is None:

            conn.rollback()

            flash(
                f"Kendaraan {plat} tidak ditemukan "
                "dalam daftar parkir aktif!",
                "error"
            )

            return redirect(url_for("home"))

        waktu_masuk = datetime.strptime(
            kendaraan["waktu_masuk"],
            "%Y-%m-%d %H:%M:%S"
        )

        waktu_keluar = datetime.now()

        selisih = max(
            0,
            (waktu_keluar - waktu_masuk)
            .total_seconds()
        )

        durasi_menit = max(
            1,
            math.ceil(selisih / 60)
        )

        durasi_jam = max(
            1,
            math.ceil(selisih / 3600)
        )

        if kendaraan["jenis"] == "Motor":

            tarif = durasi_jam * TARIF_MOTOR

        else:

            tarif = durasi_jam * TARIF_MOBIL

        conn.execute("""
            UPDATE parkir
            SET
                foto_keluar = ?,
                waktu_keluar = ?,
                durasi = ?,
                tarif = ?,
                status = 'Keluar'
            WHERE id = ?
        """, (
            foto,
            waktu_keluar.strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            durasi_menit,
            tarif,
            kendaraan["id"]
        ))

        conn.commit()

        id_parkir = kendaraan["id"]

    finally:

        conn.close()

    flash(
        f"Kendaraan {plat} berhasil keluar!",
        "success"
    )

    return redirect(
        url_for("home", struk=id_parkir)
    )


# ==========================================
# 14. MENAMPILKAN STRUK PARKIR
# ==========================================

@app.route("/struk/<int:id_parkir>")
def struk(id_parkir):

    conn = koneksi_database()

    try:

        kendaraan = conn.execute("""
            SELECT *
            FROM parkir
            WHERE id = ?
        """, (id_parkir,)).fetchone()

    finally:

        conn.close()

    if kendaraan is None:

        flash(
            "Data parkir tidak ditemukan!",
            "error"
        )

        return redirect(url_for("home"))

    return tampilkan_dashboard(
        data_struk=kendaraan
    )


# ==========================================
# 15. MENAMPILKAN FOTO
# ==========================================

@app.route("/captures/<nama_file>")
def tampilkan_foto(nama_file):

    return send_from_directory(
        FOLDER_UPLOAD,
        nama_file
    )


# ==========================================
# 16. FORMAT RUPIAH
# ==========================================

@app.template_filter("rupiah")
def format_rupiah(nilai):

    return "Rp " + format(
        int(nilai), ","
    ).replace(",", ".")


# ==========================================
# 17. PENANGANAN FILE TERLALU BESAR
# ==========================================

@app.errorhandler(413)
def file_terlalu_besar(error):

    return tampilkan_dashboard(
        pesan="Ukuran foto maksimal 20 MB."
    ), 413


# ==========================================
# 18. MENJALANKAN APLIKASI
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False
    )