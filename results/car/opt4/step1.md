# Opt4 langkah 1: preset car_n4 dan verifikasi insentif menyerah (belum ada training)

Set validasi car_n4: 150 path, seed 101000+ (baru). Distribusi path, dinamika, noise, dan cost = car_n3; kenop hanya mengubah
reward. Bobot reward = argumen training Opt3 (err_norm abs, e_ref 0.03, psi_ref 10°, w_alpha 1, err_source det_clean),
w_dact 100 / 200. Tidak memakai log mobil, set uji 40 path, maupun lintasan nyata. Proses paralel: 8.

## Kenop (default mati) dan bukti preset lama identik

- `EnvConfig.alive_bonus` (default 0) ditambahkan ke reward setiap langkah.
- `EnvConfig.fail_penalty_per_step` (default None). Bila diisi, saat gagal penalti = p × sisa langkah, **menggantikan**
  `fail_penalty` 5. Sisa langkah = sisa panjang path / (v_ss · dt), yaitu laju maju nominal episode. Berlaku untuk semua
  kegagalan (diam > 3 s, |ct| ≥ ρ).
- CLI: `--alive-bonus`, `--fail-penalty-per-step` (tersimpan di `cfg_overrides` checkpoint).
- `tests/test_car_n4.py`: 7 episode preset lama (car_n3 Stanley dengan reward preset dan reward training, car_n3 Stanley
  gagal, car_n3 PPO-L Opt3, car_opt Stanley, lintasan nyata car Stanley, car_train PPO-L) **identik bit demi bit**. Reward,
  cost, dan observasi per langkah di-hash SHA-256, dengan referensi `tests/data/ref_n4_default.json` dibuat dari kode
  **sebelum** kenop (commit `eb4456b`). Uji juga mengecek bahwa di car_n4 reward = reward car_n3 + b di setiap langkah,
  penalti akhir = p × sisa langkah, dan cost/observasi tidak berubah. `tests/test_optionB.py` tetap lolos.

## Nilai b dan p (`calib.json`)

| w_dact | r_Stanley k=1 per langkah (tanpa bonus) | b = 1 − r | p = b + \|r\| | cek di car_n4: reward Stanley/langkah |
|---|---|---|---|---|
| 100 | −7.071 (per episode −6.91 ± 4.36) | **8.071** | **15.142** | +1.000 (termasuk penalti gagal +0.866) |
| 200 | −7.355 (per episode −7.19 ± 4.42) | **8.355** | **15.709** | +1.000 (termasuk penalti gagal +0.861) |

r = jumlah reward / jumlah langkah atas 150 episode (tanpa penalti gagal; Stanley gagal 5/150). Preset `car_n4` berisi nilai
w_dact 100. Training w_dact 200 memberi b dan p lewat CLI.

## Batas cost (`costs_car_n4.json`)

Stanley k=1 di distribusi training car_n4 (300 episode, seed 70000+, sama dengan Opt3): J_C = 147.75 ± 94.04, gagal 2 %,
sehingga **d_L = 0.95 × J_C = 140.37**. Hasilnya identik per episode dengan car_n3 (cost tidak diubah), jadi batasnya sama dengan Opt3.

## Verifikasi insentif menyerah: policy Opt3 (12 val_best) di car_n4 (`incentive.json`, `incentive_togo.json`)

**1. Gagal vs menyelesaikan lintasan** (cara Opt3: laju reward run itu sendiri × sisa langkah).
Dengan bonus, laju reward run Opt3 = −2.2 s/d +3.4 per langkah (11 dari 12 positif), jauh di atas batas −p (−15.1 / −15.7).
Di **12/12 policy dan 487/487 episode gagal**, gagal menurunkan return:
- tanpa diskon dan dengan γ = 0.99: untung menyerah paling besar **−1389**, selalu < 0;
- objektif Lagrangian (λ rata-rata 25 % iterasi terakhir run Opt3) juga selalu < 0.

Bandingkan Opt3 (car_n3): untung Lagrangian +1600 s/d +4200.

**2. Uji ketat: gagal lebih awal di langkah t vs trajektori yang benar-benar terjadi** (yang tetap gagal nanti).
D(t) = G_nyata(t) − (−p × sisa_langkah(t)); D < 0 berarti gagal di t memberi return lebih tinggi.

| reward | langkah bergerak dengan D < 0, tanpa diskon | episode | dengan diskon γ 0.99 | episode |
|---|---|---|---|---|
| car_n4 seperti diminta | 79 190 / 312 534 (25 %) | **487/487** | 354 (0.1 ‰) | 4/487 |
| (A) reward saat diam ≥ 0 | 46 241 | 487/487 | 327 | 4/487 |
| (B) r_k ≥ −p × progres_k | 7 682 (sisa: langkah gagal belum dibatasi, min −36) | 487/487 | **0** | **0/487** |

Penyebabnya: sebelum gagal, mobil diam 3 s (90 langkah) **tanpa progres**, sedangkan reward per langkahnya tetap negatif
meskipun sudah ada bonus (error besar). Reward lokal 1 s terakhir di bawah −p terjadi pada 35/311 (w_dact 100) dan 7/176
(w_dact 200) episode, dengan minimum −36/langkah, dan satu langkah sampai −422. Penalti p × sisa langkah tidak berkurang selama
diam. Akibatnya, **bila kegagalan sudah pasti**, gagal lebih awal masih lebih menguntungkan (tanpa diskon). Insentif sisa ini
**bukan** insentif untuk tidak menyelesaikan lintasan: butir 1 selalu < 0. Yang tersisa adalah "kalau sudah pasti gagal,
gagal cepat". Dengan diskon yang dioptimalkan PPO, efeknya hampir hilang (4 episode).

**(B)** adalah syarat cukup. Bila setiap langkah (termasuk langkah gagal) memenuhi r_k ≥ −p × progres_k (progres dalam
langkah nominal; saat diam ≥ 0), maka Σ r_k ≥ −p × (sisa(t) − sisa(T)), sehingga D(t) ≥ 0 untuk semua t. Gagal lebih awal
kemudian **selalu** menurunkan return, tanpa maupun dengan diskon. Konsekuensinya, reward di keadaan sangat buruk dipotong
(< −15/langkah saat bergerak; < 0 saat diam), sehingga sinyal reward di keadaan terburuk melemah. Uji offline (B) di atas
belum membatasi langkah gagal itu sendiri; implementasi di env akan membatasinya.

**Keputusan yang diperlukan sebelum training:** (i) jalankan car_n4 seperti diminta, atau (ii) tambahkan (B) sebagai kenop
ketiga (default mati, preset lama identik) agar syarat "selalu" terpenuhi secara matematis.
