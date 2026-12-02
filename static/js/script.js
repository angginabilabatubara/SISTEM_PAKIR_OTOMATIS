
// ==========================================
// 1. ELEMEN HTML
// ==========================================

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const cameraStatus = document.getElementById("cameraStatus");
const liveResult = document.getElementById("liveDetectionResult");

let stream = null;
let fotoUrl = null;

let detectionActive = false;
let detectionBusy = false;


// ==========================================
// 2. MENGAKTIFKAN KAMERA
// ==========================================

async function mulaiKamera() {

    try {

        if (stream) {
            matikanKamera();
        }

        stream = await navigator.mediaDevices.getUserMedia({

            video: {
                width: {
                    ideal: 1280
                },
                height: {
                    ideal: 720
                }
            },

            audio: false

        });

        video.srcObject = stream;

        await video.play();

        cameraStatus.textContent =
            "Kamera berhasil diaktifkan.";

        if (liveResult) {
            liveResult.textContent =
                "Kamera aktif. Memulai deteksi kendaraan...";
        }

        detectionActive = true;

        // Memulai deteksi otomatis
        deteksiOtomatis();

    } catch (error) {

        console.error("Kesalahan kamera:", error);

        cameraStatus.textContent =
            "Kamera tidak dapat diakses. Periksa izin kamera browser.";

    }

}


// ==========================================
// 3. DETEKSI OTOMATIS WEBCAM
// ==========================================

async function deteksiOtomatis() {

    if (!detectionActive || !stream) {
        return;
    }

    if (detectionBusy) {
        return;
    }

    if (!video.videoWidth || !video.videoHeight) {

        setTimeout(deteksiOtomatis, 500);

        return;

    }

    detectionBusy = true;

    try {

        // Mengambil gambar dari webcam

        const lebar = 960;

        const skala = lebar / video.videoWidth;

        canvas.width = lebar;

        canvas.height = Math.round(
            video.videoHeight * skala
        );

        const context = canvas.getContext("2d");

        context.drawImage(
            video,
            0,
            0,
            canvas.width,
            canvas.height
        );

        // Mengubah gambar menjadi Blob

        const blob = await new Promise(resolve => {

            canvas.toBlob(
                resolve,
                "image/jpeg",
                0.90
            );

        });

        if (!blob) {
            throw new Error("Gagal mengambil gambar webcam.");
        }

        // Mengirim gambar ke Flask

        const formData = new FormData();

        formData.append(
            "foto",
            blob,
            "webcam_live.jpg"
        );

        const response = await fetch(
            "/deteksi_webcam",
            {
                method: "POST",
                body: formData
            }
        );

        const hasil = await response.json();

        if (!response.ok || !hasil.berhasil) {

            throw new Error(
                hasil.pesan || "Proses deteksi gagal."
            );

        }

        // Mengambil hasil YOLO dan EasyOCR

        const jenis = hasil.jenis || "Tidak terdeteksi";

        const plat = hasil.plat || "Belum terbaca";

        const confidenceKendaraan =
            (hasil.confidence_kendaraan * 100).toFixed(1);

        const confidencePlat =
            (hasil.confidence_plat * 100).toFixed(1);

        // Menampilkan hasil deteksi

        if (liveResult) {

            liveResult.textContent =
                "HASIL DETEKSI LANGSUNG\n\n" +
                "Jenis kendaraan: " + jenis + "\n" +
                "Nomor plat: " + plat + "\n" +
                "Confidence kendaraan: " +
                confidenceKendaraan + "%\n" +
                "Confidence lokasi plat: " +
                confidencePlat + "%";

            if (
                jenis === "Tidak terdeteksi" &&
                plat === "Belum terbaca"
            ) {

                liveResult.className =
                    "alert alert-info";

            } else {

                liveResult.className =
                    "alert alert-success";

            }

        }

    } catch (error) {

        console.error("Kesalahan deteksi:", error);

        if (liveResult) {

            liveResult.textContent =
                "Deteksi gagal. Sistem akan mencoba kembali.";

            liveResult.className =
                "alert alert-error";

        }

    } finally {

        detectionBusy = false;

        // Mengulangi deteksi selama kamera aktif

        if (detectionActive && stream) {

            setTimeout(
                deteksiOtomatis,
                1200
            );

        }

    }

}


// ==========================================
// 4. MEMATIKAN KAMERA
// ==========================================

function matikanKamera() {

    detectionActive = false;

    if (stream) {

        stream.getTracks().forEach(track => {
            track.stop();
        });

        stream = null;

    }

    video.srcObject = null;

    cameraStatus.textContent =
        "Kamera dimatikan.";

    if (liveResult) {

        liveResult.textContent =
            "Deteksi otomatis dihentikan.";

        liveResult.className =
            "alert alert-info";

    }

}


// ==========================================
// 5. MENGAMBIL GAMBAR WEBCAM
// ==========================================

function ambilGambar() {

    if (!stream || !video.videoWidth) {

        cameraStatus.textContent =
            "Aktifkan kamera terlebih dahulu!";

        return;

    }

    canvas.width = video.videoWidth;

    canvas.height = video.videoHeight;

    const context = canvas.getContext("2d");

    context.drawImage(
        video,
        0,
        0,
        canvas.width,
        canvas.height
    );

    canvas.toBlob(function(blob) {

        if (!blob) {

            cameraStatus.textContent =
                "Gagal mengambil gambar.";

            return;

        }

        const file = new File(

            [blob],

            "webcam_" + Date.now() + ".jpg",

            {
                type: "image/jpeg"
            }

        );

        const inputFoto =
            document.getElementById("foto");

        const formUpload =
            document.getElementById("uploadForm");

        if (!inputFoto || !formUpload) {

            cameraStatus.textContent =
                "Form upload tidak ditemukan.";

            return;

        }

        const dataTransfer = new DataTransfer();

        dataTransfer.items.add(file);

        inputFoto.files = dataTransfer.files;

        cameraStatus.textContent =
            "Gambar berhasil diambil. Memproses deteksi...";

        // Mematikan kamera sebelum upload

        matikanKamera();

        // Mengirim gambar ke proses deteksi Flask

        formUpload.requestSubmit();

    }, "image/jpeg", 0.95);

}


// ==========================================
// 6. PREVIEW FOTO UPLOAD
// ==========================================

function previewFoto(event) {

    const file = event.target.files[0];

    const preview =
        document.getElementById("previewFoto");

    const icon =
        document.getElementById("uploadIcon");

    if (!preview || !icon) {
        return;
    }

    if (fotoUrl) {

        URL.revokeObjectURL(fotoUrl);

        fotoUrl = null;

    }

    if (!file) {

        preview.hidden = true;

        icon.hidden = false;

        return;

    }

    fotoUrl = URL.createObjectURL(file);

    preview.src = fotoUrl;

    preview.hidden = false;

    icon.hidden = true;

}


// ==========================================
// 7. LOADING DETEKSI FOTO
// ==========================================

const formUpload =
    document.getElementById("uploadForm");

if (formUpload) {

    formUpload.addEventListener(
        "submit",
        function() {

            const loading =
                document.getElementById("loadingFoto");

            const tombol =
                document.getElementById("btnFoto");

            if (loading) {
                loading.style.display = "block";
            }

            if (tombol) {
                tombol.disabled = true;
            }

        }
    );

}


// ==========================================
// 8. SCROLL OTOMATIS KE HASIL DETEKSI
// ==========================================

const hasil =
    document.getElementById("hasilDeteksi");

if (hasil) {

    hasil.scrollIntoView({
        behavior: "smooth"
    });

}


// ==========================================
// 9. SCROLL OTOMATIS KE STRUK
// ==========================================

const struk =
    document.getElementById("strukParkir");

if (struk) {

    struk.scrollIntoView({
        behavior: "smooth"
    });

}
