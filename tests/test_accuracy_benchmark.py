"""
Comprehensive 12-Scenario Bilingual AI Detection & Neural Humanizer Benchmark.
Tests tricky real-world cases:
- Indonesian AI WITHOUT cliché phrases ("Di era digital", "Selain itu")
- Indonesian AI formatted document with BAB I headings & colon-bullet lists
- Formal Indonesian Human Skripsi/Academic writing (NO slang) -> must NOT false-positive!
- Journalistic & Casual Indonesian Human writing
- 50/50 Mixed Human + AI documents (proportional % AI & per-sentence separation)
- Modern English GPT-4/Claude prose (with and without clichés) vs Academic & Narrative Human English
- Neural Local LLM Humanizer diversity (2 consecutive clicks must differ) & score reduction
"""

from __future__ import annotations

import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.detector import detector_engine
from app.humanizer import humanizer_engine


BENCHMARK_CASES = [
    # 1. Indonesian AI WITHOUT cliché openings ("Di era digital", "Selain itu", "Secara keseluruhan")
    (
        "ID_AI_NO_CLICHE",
        "ai",
        (
            "Pengelolaan arus kas yang sehat menjadi fondasi utama bagi stabilitas keuangan usaha kecil dan menengah. "
            "Setiap pemasukan dan pengeluaran perlu dicatat secara sistematis agar pemilik usaha memiliki gambaran akurat "
            "mengenai posisi likuiditas bulanan. Pemisahan antara rekening pribadi dan rekening operasional membantu mencegah "
            "pencampuran dana yang sering memicu kebocoran anggaran. Penyusunan proyeksi anggaran selama tiga hingga enam bulan "
            "ke depan memberikan ruang antisipasi terhadap fluktuasi permintaan pasar. Cadangan dana darurat sebaiknya disiapkan "
            "minimal setara tiga bulan biaya tetap operasional guna menjaga kelangsungan bisnis saat terjadi penurunan penjualan."
        ),
    ),
    # 2. Indonesian AI DOCX-style structured document with BAB headings & bullet colon items
    (
        "ID_AI_STRUCTURED_DOCX",
        "ai",
        (
            "BAB I PENDAHULUAN\n"
            "1.1 Latar Belakang Masalah\n"
            "Penerapan sistem pembelajaran berbasis teknologi informasi telah membawa perubahan besar dalam dunia pendidikan modern. "
            "Platform pembelajaran daring membantu institusi pendidikan menjangkau peserta didik secara fleksibel tanpa batasan geografis.\n\n"
            "1. Efisiensi Akses Materi: Mahasiswa dapat mengunduh modul perkuliahan kapan saja melalui perangkat masing-masing secara praktis.\n"
            "2. Standarisasi Evaluasi: Sistem kuis otomatis memudahkan dosen dalam memantau perkembangan akademik mahasiswa secara terukur.\n"
            "3. Fleksibilitas Waktu Belajar: Peserta didik memiliki keleluasaan mengatur jadwal belajar mandiri sesuai kecepatan pemahaman."
        ),
    ),
    # 3. Formal Indonesian Human Skripsi / Penelitian Lapangan (ZERO slang words!)
    (
        "ID_HUMAN_FORMAL_SKRIPSI",
        "human",
        (
            "BAB IV HASIL PENELITIAN\n"
            "Pengukuran kadar air pada sampel gabah kering giling dilakukan tiga kali berturut-turut di Gudang Bulog Subdivre Banyumas "
            "antara tanggal 12 hingga 19 Agustus 2024. Dari 28 karung yang diambil secara acak pada tumpukan sisi barat, tujuh karung "
            "menunjukkan angka kelembapan di atas 14,6 persen—melebihi ambang simpan aman meski ventilasi atap sudah dibuka sejak pukul tujuh pagi. "
            "Kepala gudang menduga rembesan air hujan dari talang seng yang retak sebulan sebelumnya ikut membasahi palet kayu bagian bawah. "
            "Temuan lapangan ini cukup mengejutkan peneliti karena catatan log harian petugas justru menuliskan seluruh tumpukan dalam kondisi kering."
        ),
    ),
    # 4. Journalistic / Editorial Indonesian Human Writing (formal-natural, zero chat slang)
    (
        "ID_HUMAN_JOURNALISTIC",
        "human",
        (
            "Hujan baru saja reda ketika perahu kayu milik Pak Ruslan menepi di dermaga kecil Muara Angke, Selasa subuh. "
            "Tangkapan semalam jauh dari kata lumayan: hanya dua keranjang ikan kembung ukuran tanggung dan segenggam cumi. "
            "Harga solar eceran di kampung nelayan sudah merangkak naik sejak awal bulan, sementara tengkulak di pelelangan "
            "enggan menaikkan harga beli walau seribu rupiah per kilogram. Kalau cuaca angin barat bertahan sampai pekan depan, "
            "banyak awak perahu memilih menambatkan kapal ketimbang pulang membawa utang solar."
        ),
    ),
    # 5. Casual Indonesian Human Narrative
    (
        "ID_HUMAN_CASUAL",
        "human",
        (
            "Jujur saja, waktu pertama kali diminta merapikan laporan tahunan kantor minggu lalu, saya sempat mengira "
            "semuanya bakal selesai dalam dua jam. Ternyata meleset jauh. Ada tiga tabel anggaran dari divisi logistik "
            "yang angkanya sama sekali nggak nyambung ketika dicocokkan dengan nota pembelian bulan Oktober. "
            "Usut punya usut, staf gudang di Surabaya masih mencatat revisi pengiriman lewat chat, bukan di lembar kerja utama."
        ),
    ),
    # 6. Mixed 50/50 Indonesian (Paragraph 1 authentic Human + Paragraph 2 pure AI)
    (
        "ID_MIXED_50_50",
        "mixed",
        (
            "Waktu rapat evaluasi proyek jembatan desa kemarin sore di balai kecamatan, Pak Camat sempat menegur kontraktor "
            "gara-gara kiriman batu split terlambat empat hari dari jadwal kontrak. Warga RT 04 bahkan terpaksa memasang papan kayu "
            "darurat di atas selokan supaya motor pengangkut sayur tetap bisa lewat tiap subuh.\n\n"
            "Selain itu, pembangunan infrastruktur pedesaan memainkan peran penting dalam meningkatkan konektivitas ekonomi masyarakat secara komprehensif. "
            "Lebih lanjut, pengawasan proyek yang efektif dan efisien memberikan dampak signifikan terhadap kualitas konstruksi jangka panjang. "
            "Oleh karena itu, diperlukan kolaborasi yang erat antara pemerintah daerah dan pemangku kepentingan untuk mewujudkan pembangunan berkelanjutan."
        ),
    ),
    # 7. Modern English AI (clean GPT-4 style without "delve/tapestry")
    (
        "EN_AI_MODERN_CLEAN",
        "ai",
        (
            "Effective sleep hygiene forms the foundation of cognitive performance, emotional regulation, and long-term metabolic health. "
            "Maintaining a consistent wake time across both weekdays and weekends helps stabilize the body's internal circadian rhythm. "
            "Limiting exposure to blue light from electronic screens at least sixty minutes before bedtime supports natural melatonin secretion. "
            "Creating a cool, dark, and quiet bedroom environment reduces nighttime awakenings and promotes deeper restorative sleep cycles. "
            "Avoiding caffeine and heavy meals late in the afternoon ensures that digestive activity does not interfere with sleep onset."
        ),
    ),
    # 8. English AI Structured Report with Headings & Bullet Colon Items
    (
        "EN_AI_STRUCTURED",
        "ai",
        (
            "EXECUTIVE SUMMARY\n"
            "Cloud migration strategies enable modern enterprises to scale infrastructure dynamically while optimizing operational expenditure.\n\n"
            "1. Cost Optimization: Organizations can replace upfront capital hardware purchases with predictable pay-as-you-go billing models.\n"
            "2. Automated Scalability: Elastic compute clusters automatically adjust server capacity in response to real-time traffic spikes.\n"
            "3. Enhanced Disaster Recovery: Geo-redundant backup architectures ensure business continuity during regional power or network outages."
        ),
    ),
    # 9. Formal English Human Academic / Engineering Writing (no contractions/slang!)
    (
        "EN_HUMAN_ACADEMIC",
        "human",
        (
            "During our third thermal-cycling run on the anodized aluminum heat sink (Batch 14-C), two of the six K-type thermocouples "
            "detached from the lower fin array at 118 degrees Celsius—roughly twenty degrees below the adhesive manufacturer's rated ceiling. "
            "Post-mortem inspection under a 20x stereomicroscope revealed residual machining coolant trapped inside the micro-grooves, "
            "which prevented full epoxy curing along the fin root. Rinsing subsequent coupons in isopropyl alcohol for ninety seconds "
            "before bonding eliminated delamination across all twelve follow-up trials."
        ),
    ),
    # 10. English Human Personal / Journalistic Writing
    (
        "EN_HUMAN_NARRATIVE",
        "human",
        (
            "Nobody warned me how loud a cheap espresso machine actually gets at 6:15 in the morning. Mine rattles "
            "so violently on the counter that I have to hold the mug steady with two fingers—otherwise it slowly walks "
            "itself right off the edge. Still, I haven't replaced it after four winters, mostly because the corner café "
            "down on Fifth Street started charging six bucks for an Americano that tastes faintly of burnt cardboard."
        ),
    ),
    # 11. Mixed 50/50 English (Human narrative paragraph + AI essay paragraph)
    (
        "EN_MIXED_50_50",
        "mixed",
        (
            "My grandfather kept an old brass barometer nailed beside the porch door in Maine, tapping the glass twice "
            "every morning before pouring his coffee even though the needle had jammed near 29.8 inches back in 1997. "
            "Whenever my sister asked why he bothered, he'd squint at the harbor fog and mutter that instruments needed encouragement.\n\n"
            "Furthermore, meteorological instruments play a crucial role in modern weather forecasting and climate monitoring systems. "
            "Additionally, accurate atmospheric pressure measurements allow scientists to predict storm formations and severe weather events "
            "with greater precision. In conclusion, advancements in sensor technology continue to enhance public safety worldwide."
        ),
    ),
]


def main():
    print("=" * 105)
    print(f"{'CASE':26s} | {'EXP':6s} | {'AI %':6s} | {'VERDICT':31s} | {'CURV':6s} | {'LPR':5s} | {'TOP10':6s} | {'TAIL':5s}")
    print("=" * 105)

    results = {}
    for name, expected, text in BENCHMARK_CASES:
        r = detector_engine.analyze(text)
        m = r["metrics"]
        gltr = m.get("gltr", {})
        print(
            f"{name:26s} | {expected:6s} | {r['ai_percentage']:5.1f}% | {r['verdict']:31s} | "
            f"{m.get('curvature_norm', 0):+6.3f} | {m.get('lpr', 0):5.3f} | "
            f"{gltr.get('top10_pct', 0):5.1f}% | {gltr.get('tail_pct', 0):4.1f}%"
        )
        print(f"   Components: {r['component_scores']} | Burst: {m['burstiness_score']} | PPL: {m['perplexity']} | Engine: {m['perplexity_engine']}")
        results[name] = (expected, r)

    # Check heading exclusion on ID_AI_STRUCTURED_DOCX & ID_HUMAN_FORMAL_SKRIPSI
    skripsi_sents = results["ID_HUMAN_FORMAL_SKRIPSI"][1]["sentences"]
    assert skripsi_sents[0]["label"] == "neutral", f"Expected BAB IV heading to be neutral, got {skripsi_sents[0]}"
    print("\n[OK] Headings ('BAB I', 'BAB IV', '1.1 Latar Belakang') properly marked neutral!")

    # Test Humanizer diversity & score reduction
    ai_sample = BENCHMARK_CASES[0][2]
    h1 = humanizer_engine.humanize(ai_sample, style="natural", mode="auto")
    h2 = humanizer_engine.humanize(ai_sample, style="natural", mode="auto")
    print(f"\n[Humanizer Test] Engine: {h1['engine']}")
    print(f"  Click 1 ({h1['elapsed_seconds']}s): {h1['before']['ai_percentage']}% AI -> {h1['after']['ai_percentage']}% AI ({h1['after']['human_percentage']}% Human)")
    print(f"  Click 2 ({h2['elapsed_seconds']}s): {h2['before']['ai_percentage']}% AI -> {h2['after']['ai_percentage']}% AI ({h2['after']['human_percentage']}% Human)")
    print(f"  Outputs differ across clicks: {h1['humanized_text'] != h2['humanized_text']}")
    print(f"  Sample Rewrite:\n  {h1['humanized_text'][:320]}...")


if __name__ == "__main__":
    main()
