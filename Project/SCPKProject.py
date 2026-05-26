import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz
import skfuzzy.control as ctrl

st.set_page_config(page_title="SPK Beasiswa Fuzzy Mamdani", page_icon="🎓", layout="wide")
DEFAULT_DATASET = "Dataset_Beasiswa_BAZNAS_Indonesia.csv"

st.markdown("""
<style>
.stApp {
    background: #dbeafe;
}
section[data-testid="stSidebar"] {
    background-color: #1E3A5F;
}
section[data-testid="stSidebar"] * {
    color: white;
}
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea,
section[data-testid="stSidebar"] select {
    color: black !important;
    background-color: white !important;
}
</style>
""", unsafe_allow_html=True)

# DATA
@st.cache_data
def load_data():
    return pd.read_csv(DEFAULT_DATASET)


def rapikan_dataset(df):
    df = df.copy()
    wajib = [
        "ID", "Nama", "Pendapatan_Keluarga", "Jumlah_Tanggungan", "IPK",
        "Semester", "Usia", "Status_Orang_Tua", "Skor_Motivasi"
    ]
    # Pastikan semua kolom wajib ada
    for kolom in wajib:
        if kolom not in df.columns:
            st.error(f"Kolom '{kolom}' tidak ditemukan di dataset.")
            st.stop()
    # Pastikan tipe data benar
    for kolom in ["Pendapatan_Keluarga", "Jumlah_Tanggungan", "IPK", "Semester", "Usia", "Skor_Motivasi"]:
        df[kolom] = pd.to_numeric(df[kolom], errors="coerce")

    # Mengisi nilai kosong dengan nilai default
    df["Pendapatan_Keluarga"] = df["Pendapatan_Keluarga"].fillna(0)
    df["Jumlah_Tanggungan"] = df["Jumlah_Tanggungan"].fillna(1)
    df["IPK"] = df["IPK"].fillna(0)
    df["Semester"] = df["Semester"].fillna(1)
    df["Usia"] = df["Usia"].fillna(18)
    df["Skor_Motivasi"] = df["Skor_Motivasi"].fillna(0)
    return df

# Untuk mengubah status orang tua menjadi skor numerik agar bisa diproses di fuzzy. Skor ini hanya untuk keperluan input ke sistem fuzzy, bukan skor akhir.
def status_to_score(status):
    mapping = {
        "Lengkap": 30,
        "Piatu": 65,
        "Yatim": 75,
        "Yatim Piatu": 95
    }
    return mapping.get(str(status).strip(), 50)

# Untuk mengubah skor defuzzifikasi menjadi label status rekomendasi
def label_hasil(score):
    if score >= 80:
        return "Sangat Rekomen"
    if score >= 65:
        return "Direkomendasi"
    if score >= 50:
        return "Dipertimbangkan"
    return "Tidak Direkomendasikan"

# Fungsi untuk memberikan alasan rekomendasi berdasarkan derajat keanggotaan fuzzy. Ini akan membantu memberikan insight kenapa seorang mahasiswa masuk kategori tertentu.
def alasan_rekomendasi(row):
    plus, minus = [], []

    if row["mu_Pendapatan_Rendah"] >= 0.5:
        plus.append("pendapatan per tanggungan rendah")
    elif row["mu_Pendapatan_Tinggi"] >= 0.5:
        minus.append("pendapatan per tanggungan cukup tinggi")

    if row["mu_Tanggungan_Banyak"] >= 0.5:
        plus.append("jumlah tanggungan banyak")
    elif row["mu_Tanggungan_Sedikit"] >= 0.5:
        minus.append("jumlah tanggungan sedikit")

    if row["mu_IPK_Tinggi"] >= 0.5:
        plus.append("IPK tinggi")
    elif row["mu_IPK_Rendah"] >= 0.5:
        minus.append("IPK masih rendah")

    if row["mu_Status_Prioritas"] >= 0.5:
        plus.append("status orang tua menjadi prioritas bantuan")

    if row["mu_Motivasi_Tinggi"] >= 0.5:
        plus.append("skor motivasi tinggi")
    elif row["mu_Motivasi_Rendah"] >= 0.5:
        minus.append("skor motivasi masih rendah")

    # Jika tidak ada plus atau minus yang dominan, bisa memberikan alasan netral
    if plus and minus:
        return "Layak karena " + ", ".join(plus) + "; tetapi " + ", ".join(minus) + "."
    if plus:
        return "Layak karena " + ", ".join(plus) + "."
    if minus:
        return "Kurang kuat karena " + ", ".join(minus) + "."
    return "Nilai kriteria dominan berada pada kategori sedang sehingga masih perlu dipertimbangkan."

# untuk membuat sistem fuzzy Mamdani dengan variabel dan aturan yang sudah ditentukan. 
# Fungsi ini akan dipanggil sekali dan hasilnya akan disimpan di cache agar tidak perlu dibuat ulang 
# setiap kali perhitungan dilakukan. Ini akan meningkatkan performa aplikasi saat menghitung untuk banyak data mahasiswa.
@st.cache_resource
def buat_sistem_mamdani():
    pendapatan = ctrl.Antecedent(np.arange(0, 5000001, 50000), "pendapatan")
    tanggungan = ctrl.Antecedent(np.arange(1, 11, 1), "tanggungan")
    ipk = ctrl.Antecedent(np.arange(0, 4.01, 0.01), "ipk")
    status = ctrl.Antecedent(np.arange(0, 101, 1), "status")
    motivasi = ctrl.Antecedent(np.arange(0, 101, 1), "motivasi")
    kelayakan = ctrl.Consequent(np.arange(0, 101, 1), "kelayakan")

    # Input: pendapatan per tanggungan. Ini cost, jadi rendah = lebih layak.
    pendapatan["rendah"] = fuzz.trapmf(pendapatan.universe, [0, 0, 700000, 1200000])
    pendapatan["sedang"] = fuzz.trimf(pendapatan.universe, [800000, 1600000, 2500000])
    pendapatan["tinggi"] = fuzz.trapmf(pendapatan.universe, [2000000, 3500000, 5000000, 5000000])

    tanggungan["sedikit"] = fuzz.trapmf(tanggungan.universe, [1, 1, 1, 2])
    tanggungan["sedang"] = fuzz.trimf(tanggungan.universe, [1, 3, 5])
    tanggungan["banyak"] = fuzz.trapmf(tanggungan.universe, [4, 5, 10, 10])

    ipk["rendah"] = fuzz.trapmf(ipk.universe, [0, 0, 2.5, 2.8])
    ipk["sedang"] = fuzz.trimf(ipk.universe, [2.6, 3.1, 3.5])
    ipk["tinggi"] = fuzz.trapmf(ipk.universe, [3.3, 3.7, 4.0, 4.0])

    status["biasa"] = fuzz.trapmf(status.universe, [0, 0, 30, 55])
    status["cukup_prioritas"] = fuzz.trimf(status.universe, [45, 65, 80])
    status["prioritas"] = fuzz.trapmf(status.universe, [70, 85, 100, 100])

    motivasi["rendah"] = fuzz.trapmf(motivasi.universe, [0, 0, 55, 65])
    motivasi["sedang"] = fuzz.trimf(motivasi.universe, [60, 75, 85])
    motivasi["tinggi"] = fuzz.trapmf(motivasi.universe, [80, 90, 100, 100])

    kelayakan["tidak_layak"] = fuzz.trapmf(kelayakan.universe, [0, 0, 35, 50])
    kelayakan["dipertimbangkan"] = fuzz.trimf(kelayakan.universe, [40, 55, 70])
    kelayakan["layak"] = fuzz.trimf(kelayakan.universe, [60, 75, 90])
    kelayakan["sangat_layak"] = fuzz.trapmf(kelayakan.universe, [80, 90, 100, 100])

    # Aturan fuzzy berdasarkan kombinasi kriteria. Aturan ini dirancang untuk mencerminkan logika yang masuk akal dalam konteks seleksi beasiswa, 
    # dengan mempertimbangkan faktor-faktor seperti kebutuhan finansial, prestasi akademik, dan motivasi.
    rules = [
        ctrl.Rule(pendapatan["rendah"] & tanggungan["banyak"] & ipk["tinggi"], kelayakan["sangat_layak"]),
        ctrl.Rule(pendapatan["rendah"] & status["prioritas"], kelayakan["sangat_layak"]),
        ctrl.Rule(pendapatan["rendah"] & motivasi["tinggi"] & ipk["tinggi"], kelayakan["sangat_layak"]),
        ctrl.Rule(pendapatan["sedang"] & tanggungan["banyak"] & ipk["tinggi"], kelayakan["layak"]),
        ctrl.Rule(pendapatan["sedang"] & motivasi["tinggi"] & status["prioritas"], kelayakan["layak"]),
        ctrl.Rule(pendapatan["rendah"] & tanggungan["sedang"] & motivasi["sedang"], kelayakan["layak"]),
        ctrl.Rule(pendapatan["rendah"] & tanggungan["sedang"] & motivasi["tinggi"], kelayakan["layak"]),
        ctrl.Rule(status["prioritas"] & tanggungan["banyak"], kelayakan["layak"]),
        ctrl.Rule(pendapatan["sedang"] & ipk["tinggi"] & motivasi["tinggi"], kelayakan["layak"]),
        ctrl.Rule(pendapatan["sedang"] & ipk["sedang"] & motivasi["sedang"], kelayakan["dipertimbangkan"]),
        ctrl.Rule(pendapatan["rendah"] & ipk["rendah"], kelayakan["dipertimbangkan"]),
        ctrl.Rule(motivasi["tinggi"] & ipk["rendah"], kelayakan["dipertimbangkan"]),
        ctrl.Rule(pendapatan["tinggi"] & tanggungan["banyak"] & status["prioritas"], kelayakan["dipertimbangkan"]),
        ctrl.Rule(pendapatan["tinggi"] & tanggungan["sedikit"], kelayakan["tidak_layak"]),
        ctrl.Rule(ipk["rendah"] & motivasi["rendah"], kelayakan["tidak_layak"]),
        ctrl.Rule(pendapatan["tinggi"] & status["biasa"] & tanggungan["sedikit"], kelayakan["tidak_layak"]),
    ]

# Membuat sistem kontrol fuzzy dengan aturan yang sudah didefinisikan. Sistem ini akan digunakan untuk melakukan inferensi fuzzy dan defuzzifikasi saat menghitung kelayakan setiap mahasiswa.
    sistem = ctrl.ControlSystem(rules)
    variabel = {
        "pendapatan": pendapatan,
        "tanggungan": tanggungan,
        "ipk": ipk,
        "status": status,
        "motivasi": motivasi,
        "kelayakan": kelayakan,
    }
    return sistem, variabel

# Fungsi untuk menghitung derajat keanggotaan suatu nilai pada label tertentu dari variabel fuzzy. 
def derajat(variable, label, value):
    return float(fuzz.interp_membership(variable.universe, variable[label].mf, value))

#
def hitung_fuzzy_mamdani(df, kuota):
    sistem, var = buat_sistem_mamdani()
    hasil = df.copy()
    hasil["Pendapatan_per_Tanggungan"] = hasil["Pendapatan_Keluarga"] / hasil["Jumlah_Tanggungan"].replace(0, 1)
    hasil["Status_Skor"] = hasil["Status_Orang_Tua"].apply(status_to_score)

    skor = []
    detail_rows = []

    for _, row in hasil.iterrows():
        p = float(np.clip(row["Pendapatan_per_Tanggungan"], 0, 5000000))
        t = float(np.clip(row["Jumlah_Tanggungan"], 1, 10))
        i = float(np.clip(row["IPK"], 0, 4))
        s = float(np.clip(row["Status_Skor"], 0, 100))
        m = float(np.clip(row["Skor_Motivasi"], 0, 100))

        sim = ctrl.ControlSystemSimulation(sistem)
        sim.input["pendapatan"] = p
        sim.input["tanggungan"] = t
        sim.input["ipk"] = i
        sim.input["status"] = s
        sim.input["motivasi"] = m
        sim.compute()

        # Ambil hasil defuzzifikasi untuk variabel kelayakan
        nilai = float(sim.output.get("kelayakan", 0))
        skor.append(nilai)

        detail_rows.append({
            "mu_Pendapatan_Rendah": derajat(var["pendapatan"], "rendah", p),
            "mu_Pendapatan_Sedang": derajat(var["pendapatan"], "sedang", p),
            "mu_Pendapatan_Tinggi": derajat(var["pendapatan"], "tinggi", p),
            "mu_Tanggungan_Sedikit": derajat(var["tanggungan"], "sedikit", t),
            "mu_Tanggungan_Sedang": derajat(var["tanggungan"], "sedang", t),
            "mu_Tanggungan_Banyak": derajat(var["tanggungan"], "banyak", t),
            "mu_IPK_Rendah": derajat(var["ipk"], "rendah", i),
            "mu_IPK_Sedang": derajat(var["ipk"], "sedang", i),
            "mu_IPK_Tinggi": derajat(var["ipk"], "tinggi", i),
            "mu_Status_Biasa": derajat(var["status"], "biasa", s),
            "mu_Status_Cukup_Prioritas": derajat(var["status"], "cukup_prioritas", s),
            "mu_Status_Prioritas": derajat(var["status"], "prioritas", s),
            "mu_Motivasi_Rendah": derajat(var["motivasi"], "rendah", m),
            "mu_Motivasi_Sedang": derajat(var["motivasi"], "sedang", m),
            "mu_Motivasi_Tinggi": derajat(var["motivasi"], "tinggi", m),
        })
    #
    detail_df = pd.DataFrame(detail_rows)
    hasil = pd.concat([hasil.reset_index(drop=True), detail_df], axis=1)
    hasil["Hasil_Defuzzifikasi"] = skor
    hasil = hasil.sort_values("Hasil_Defuzzifikasi", ascending=False).reset_index(drop=True)
    hasil["Ranking"] = hasil.index + 1
    hasil["Label_Status"] = hasil["Hasil_Defuzzifikasi"].apply(label_hasil)
    hasil["Status_Kuota"] = np.where(hasil["Ranking"] <= kuota, "Lolos Kuota", "Tidak Lolos Kuota")
    hasil["Alasan_Rekomendasi"] = hasil.apply(alasan_rekomendasi, axis=1)

    detail_mu = list(detail_df.columns)
    return hasil, detail_mu

#
def plot_membership(variable, title):
    fig, ax = plt.subplots(figsize=(7, 4))
    variable.view(ax=ax)
    ax.set_title(title)
    st.pyplot(fig)

# TAMPILAN
st.title("🎓 Sistem Pendukung Keputusan Seleksi Penerima Beasiswa")

try:
    df_awal = rapikan_dataset(load_data())
except Exception as e:
    st.error(f"Dataset belum ditemukan. Pastikan file '{DEFAULT_DATASET}' ada di folder yang sama. Error: {e}")
    st.stop()

if "df_dinamis" not in st.session_state:
    st.session_state.df_dinamis = df_awal.copy()

with st.sidebar:
    st.header("⚙️ Pengaturan")
    kuota = st.number_input("Kuota beasiswa", min_value=1, value=10, step=1)
    st.divider()
    tampil_detail_fuzzy = st.checkbox("Tampilkan detail proses fuzzy", value=True)
    tampil_grafik = st.checkbox("Tampilkan grafik hasil akhir", value=True)


tab_data, tab_hitung, tab_detail, tab_info = st.tabs([
    "📄 Dataset", "🧮 Hitung Mamdani", "🔎 Detail Mahasiswa", "ℹ️ Info Metode"
])

with tab_data:
    st.subheader("Dataset dari CSV")
    st.write(f"Jumlah data: **{len(st.session_state.df_dinamis)} baris**")
    st.dataframe(st.session_state.df_dinamis, use_container_width=True)

    st.divider()
    st.subheader("Tambah Data Mahasiswa Baru")
    with st.form("form_tambah_mahasiswa"):
        nama_baru = st.text_input("Nama Mahasiswa")
        pendapatan_baru = st.number_input("Pendapatan Keluarga", min_value=0, value=3000000, step=100000)
        tanggungan_baru = st.number_input("Jumlah Tanggungan", min_value=1, value=3, step=1)
        semester_baru = st.number_input("Semester", min_value=1, max_value=14, value=3, step=1)
        usia_baru = st.number_input("Usia", min_value=15, max_value=40, value=20, step=1)
        status_baru = st.selectbox("Status Orang Tua", ["Lengkap", "Yatim", "Piatu", "Yatim Piatu"])
        motivasi_baru = st.number_input("Skor Motivasi", min_value=0, max_value=100, value=75, step=1)
        ipk_baru = st.slider("IPK", min_value=0.0, max_value=4.0, value=3.00, step=0.01)
        submit_data = st.form_submit_button("Submit Data Mahasiswa")

    if submit_data:
        if nama_baru.strip() == "":
            st.warning("Nama mahasiswa tidak boleh kosong.")
        else:
            id_baru = int(st.session_state.df_dinamis["ID"].max()) + 1
            data_baru = pd.DataFrame([{
                "ID": id_baru,
                "Nama": nama_baru,
                "Pendapatan_Keluarga": pendapatan_baru,
                "Jumlah_Tanggungan": tanggungan_baru,
                "IPK": ipk_baru,
                "Semester": semester_baru,
                "Usia": usia_baru,
                "Status_Orang_Tua": status_baru,
                "Skor_Motivasi": motivasi_baru
            }])
            st.session_state.df_dinamis = pd.concat([st.session_state.df_dinamis, data_baru], ignore_index=True)
            st.success("Data mahasiswa baru berhasil ditambahkan.")
            st.rerun()

    if st.button("Reset Data ke CSV Awal"):
        st.session_state.df_dinamis = df_awal.copy()
        st.success("Data dikembalikan ke dataset awal.")

with tab_hitung:
    st.subheader("Perhitungan Seleksi Beasiswa - Mamdani")

    if st.button("Hitung Seleksi Beasiswa"):
        hasil, detail_mu = hitung_fuzzy_mamdani(st.session_state.df_dinamis.copy(), int(kuota))
        st.session_state["hasil"] = hasil
        st.session_state["detail_mu"] = detail_mu
        st.success("Perhitungan Mamdani berhasil dilakukan.")

    if "hasil" not in st.session_state:
        st.info("Klik tombol 'Hitung Seleksi Beasiswa' dulu untuk menampilkan ranking.")
    else:
        hasil = st.session_state["hasil"]

        st.subheader("Hasil Perankingan")
        st.dataframe(
            hasil[["Ranking", "ID", "Nama", "Hasil_Defuzzifikasi", "Label_Status", "Status_Kuota", "Alasan_Rekomendasi"]],
            use_container_width=True
        )

        if tampil_detail_fuzzy:
            st.subheader("Derajat Keanggotaan Tiap Kriteria")
            st.dataframe(
                hasil[["Ranking", "Nama"] + st.session_state["detail_mu"]],
                use_container_width=True
            )

if tampil_grafik and "hasil" in st.session_state:
    st.subheader("Grafik Hasil Akhir")

    hasil_grafik = st.session_state["hasil"]

    jumlah_grafik = min(int(kuota), len(hasil_grafik))
    data_grafik = hasil_grafik.head(jumlah_grafik).copy()

    data_grafik["Label_Grafik"] = (
        data_grafik["Ranking"].astype(str) + ". " +
        data_grafik["Nama"].astype(str) + " (ID " +
        data_grafik["ID"].astype(str) + ")"
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(data_grafik["Label_Grafik"], data_grafik["Hasil_Defuzzifikasi"])

    ax.set_xlabel("Mahasiswa")
    ax.set_ylabel("Skor Defuzzifikasi")
    ax.set_title(f"Grafik Hasil Seleksi Beasiswa Berdasarkan Kuota ({jumlah_grafik} Mahasiswa)")
    plt.xticks(rotation=45, ha="right")

    st.pyplot(fig)

with tab_detail:
    st.subheader("Detail Per Mahasiswa")
    if "hasil" not in st.session_state:
        st.warning("Hitung dulu di tab Hitung Mamdani.")
    else:
        hasil = st.session_state["hasil"]
        detail_mu = st.session_state["detail_mu"]
        pilihan = st.selectbox("Pilih mahasiswa", hasil["Nama"].tolist())
        row = hasil[hasil["Nama"] == pilihan].iloc[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ranking", int(row["Ranking"]))
        c2.metric("Skor", f"{row['Hasil_Defuzzifikasi']:.2f}")
        c3.metric("Status", row["Label_Status"])
        c4.metric("Kuota", row["Status_Kuota"])

        st.write("**Alasan rekomendasi:**", row["Alasan_Rekomendasi"])
        st.subheader("Data Asli")
        st.dataframe(
            pd.DataFrame(row[[
                "ID", "Nama", "Pendapatan_Keluarga", "Jumlah_Tanggungan",
                "Pendapatan_per_Tanggungan", "IPK", "Status_Orang_Tua", "Status_Skor", "Skor_Motivasi"
            ]]).T,
            use_container_width=True
        )

        st.subheader("Derajat Keanggotaan Fuzzy")
        mu_df = pd.DataFrame(row[detail_mu]).reset_index()
        mu_df.columns = ["Membership", "Nilai"]
        st.dataframe(mu_df, use_container_width=True)

with tab_info:
    st.subheader("Variabel Fuzzy")
    st.dataframe(pd.DataFrame({
        "Jenis": ["Input", "Input", "Input", "Input", "Input", "Output"],
        "Variabel": ["Pendapatan per Tanggungan", "Jumlah Tanggungan", "IPK", "Status Orang Tua", "Skor Motivasi", "Kelayakan Beasiswa"],
        "Himpunan": [
            "Rendah, Sedang, Tinggi",
            "Sedikit, Sedang, Banyak",
            "Rendah, Sedang, Tinggi",
            "Biasa, Cukup Prioritas, Prioritas",
            "Rendah, Sedang, Tinggi",
            "Tidak Layak, Dipertimbangkan, Layak, Sangat Layak"
        ]
    }), use_container_width=True)

    st.subheader("Rule Base")
    rules_text = [
        "IF pendapatan rendah AND tanggungan banyak AND IPK tinggi THEN sangat layak",
        "IF pendapatan rendah AND status prioritas THEN sangat layak",
        "IF pendapatan rendah AND motivasi tinggi AND IPK tinggi THEN sangat layak",
        "IF pendapatan sedang AND tanggungan banyak AND IPK tinggi THEN layak",
        "IF pendapatan sedang AND motivasi tinggi AND status prioritas THEN layak",
        "IF pendapatan rendah AND tanggungan sedang AND motivasi sedang THEN layak",
        "IF pendapatan rendah AND tanggungan sedang AND motivasi tinggi THEN layak",
        "IF status prioritas AND tanggungan banyak THEN layak",
        "IF pendapatan sedang AND IPK tinggi AND motivasi tinggi THEN layak",
        "IF pendapatan sedang AND IPK sedang AND motivasi sedang THEN dipertimbangkan",
        "IF pendapatan rendah AND IPK rendah THEN dipertimbangkan",
        "IF motivasi tinggi AND IPK rendah THEN dipertimbangkan",
        "IF pendapatan tinggi AND tanggungan banyak AND status prioritas THEN dipertimbangkan",
        "IF pendapatan tinggi AND tanggungan sedikit THEN tidak layak",
        "IF IPK rendah AND motivasi rendah THEN tidak layak",
        "IF pendapatan tinggi AND status biasa AND tanggungan sedikit THEN tidak layak",
    ]
    st.dataframe(pd.DataFrame({"No": range(1, len(rules_text) + 1), "Aturan": rules_text}), use_container_width=True)

    st.subheader("Aturan Label Status")
    st.dataframe(pd.DataFrame({
        "Rentang Skor": [">= 80", "65 - 79.99", "50 - 64.99", "< 50"],
        "Label": ["Sangat Rekomen", "Direkomendasi", "Dipertimbangkan", "Tidak Direkomendasikan"]
    }), use_container_width=True)
