import streamlit as st
import pandas as pd
import pickle

@st.cache_resource
def load_model():
    with open('rf_model.pkl', 'rb') as file:
        model = pickle.load(file)
    return model
model_rf = load_model()

st.set_page_config(page_title="Dashboard Prediksi Kelulusan", page_icon="🎓", layout="wide")

st.title("🎓 Sistem Prediksi Kelulusan Tepat Waktu")
st.write("Sistem cerdas pendeteksi dini potensi keterlambatan kelulusan mahasiswa.")
st.divider()

tab_pimpinan, tab_mahasiswa = st.tabs(["📊 Dasbor Pimpinan (Daftar Mahasiswa Berisiko)", "👤 Dasbor Mahasiswa (Cek Mandiri)"])

with tab_pimpinan:
    st.header("Daftar Mahasiswa Berisiko Lulus Tidak Tepat Waktu")
    
    try:
        df_asli = pd.read_csv('cs_students.csv')
        
        df_pred = df_asli[['Age', 'Gender', 'Python', 'SQL', 'Java']].copy()
        
        df_pred['Gender'] = df_pred['Gender'].map({'Male': 0, 'Female': 1})
        skill_map = {'Weak': 1, 'Average': 2, 'Strong': 3}
        df_pred['Python'] = df_pred['Python'].map(skill_map)
        df_pred['SQL'] = df_pred['SQL'].map(skill_map)
        df_pred['Java'] = df_pred['Java'].map(skill_map)
        
        prediksi_semua = model_rf.predict(df_pred)
        df_asli['Prediksi_Status'] = prediksi_semua
        
        df_berisiko = df_asli[df_asli['Prediksi_Status'] == 0]
        
        if len(df_berisiko) > 0:
            st.error(f"🚨 ALERT: Ditemukan **{len(df_berisiko)} Mahasiswa** yang diprediksi BERISIKO lulus lebih dari 4 tahun.")
            tabel_tampil = df_berisiko[['Student ID', 'Name', 'GPA', 'Interested Domain', 'Python', 'SQL', 'Java']]
            st.dataframe(tabel_tampil, use_container_width=True)
        
            st.subheader("💡 Rekomendasi Tindakan Pimpinan / Kaprodi:")
            st.warning("""
            1. **Pemanggilan Akademik:** Instruksikan DPA untuk memanggil nama-nama di atas.
            2. **Matrikulasi Keahlian:** Buat kelas tambahan wajib untuk bahasa pemrograman yang rata-rata bernilai *'Weak'*.
            3. **Monitoring Progress Skripsi:** Pantau jumlah bimbingan dan pengajuan judul skripsi mereka lebih awal.
            """)
        else:
            st.success("🎉 Luar Biasa! Saat ini tidak ada mahasiswa yang diprediksi berisiko.")
            
    except FileNotFoundError:
        st.error("Gagal memuat data. Pastikan file 'cs_students.csv' berada di folder yang sama dengan aplikasi ini.")

with tab_mahasiswa:
    st.header("Cek Status Prediksi Kelulusan Anda")
    st.write("Silakan masukkan profil dan IPK Anda untuk melihat prediksi AI berdasarkan keahlian teknis Anda.")
    
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Usia", min_value=17, max_value=40, value=20)
        gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])
        gpa = st.number_input("IPK Saat Ini", min_value=0.0, max_value=4.0, value=3.00, step=0.01)

    with col2:
        python_skill = st.selectbox("Kemampuan Python", ["Weak", "Average", "Strong"])
        sql_skill = st.selectbox("Kemampuan SQL", ["Weak", "Average", "Strong"])
        java_skill = st.selectbox("Kemampuan Java", ["Weak", "Average", "Strong"])

    if st.button("🚀 Lihat Prediksi Saya", type="primary"):
        gender_map = {"Male": 0, "Female": 1}
        skill_map = {"Weak": 1, "Average": 2, "Strong": 3}
        
        total_skor_skill = skill_map[python_skill] + skill_map[sql_skill] + skill_map[java_skill]
        
        input_data = pd.DataFrame([[
            age, 
            gender_map[gender], 
            skill_map[python_skill], 
            skill_map[sql_skill], 
            skill_map[java_skill]
        ]], columns=['Age', 'Gender', 'Python', 'SQL', 'Java'])
        
        prediksi_ai = model_rf.predict(input_data)[0]
        
        diintervensi = False
        if gpa < 3.6 and total_skor_skill <= 4:
            prediksi_final = 0  
            diintervensi = True
        else:
            prediksi_final = prediksi_ai
        
        st.divider()
        st.subheader(f"Hasil Analisis (IPK Anda: {gpa:.2f})")
        
        if prediksi_final == 0:
            st.error("🚨 **PREDIKSI: ANDA BERISIKO LULUS TERLAMBAT (> 4 Tahun)**")
            
            if diintervensi:
                st.warning("""
                **Pesan Sistem (Rule-Based Guardrail Aktif):**
                Sistem secara otomatis mendeteksi bahwa IPK Anda berada di bawah standar kelulusan aman (< 3.6) DAN keahlian dasar pemrograman Anda sangat minim. 
                **Rekomendasi:** Ini adalah kondisi yang sangat berisiko! Segera ikuti kursus tambahan atau *bootcamp* untuk mengejar ketertinggalan *coding* Anda!
                """)
            elif gpa >= 3.6:
                st.warning("""
                **Pesan Sistem AI:**
                Meskipun IPK Anda saat ini sangat baik (Aman), AI mendeteksi fondasi keahlian pemrograman Anda masih lemah dan berisiko menghambat penyelesaian Skripsi (Tugas Akhir). 
                **Rekomendasi:** Perkuat *skill coding* Anda dari sekarang sebelum masuk semester akhir.
                """)
            else:
                st.warning("""
                **Pesan Sistem AI:**
                Berdasarkan pola data historis, profil usia dan kemampuan Anda mengarah pada pola mahasiswa yang kesulitan lulus tepat waktu.
                **Rekomendasi:** Segera konsultasikan perbaikan nilai dan target SKS Anda dengan DPA.
                """)
        else:
            st.success("✅ **PREDIKSI: ANDA DI JALUR AMAN (Lulus Tepat Waktu)**")
            
            if gpa < 3.6:
                st.info("""
                **Pesan Sistem AI:**
                Kabar Baik! Meskipun IPK Anda belum mencapai batas ideal (3.6), AI mendeteksi profil kemampuan teknis Anda sangat potensial dan setara dengan pola mahasiswa yang lulus tepat waktu.
                **Rekomendasi:** Gunakan keahlian *coding* Anda untuk mengeksekusi proyek skripsi dengan cepat!
                """)
            else:
                st.info("""
                **Pesan Sistem AI:**
                Luar biasa! IPK tinggi dan fondasi *skill* teknis Anda sangat solid.
                **Rekomendasi:** Pertahankan nilai dan konsistensi Anda. Silakan mulai eksplorasi topik skripsi impian Anda.
                """)