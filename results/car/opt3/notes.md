## Catatan metode

**Preset car_n3** = car_n2 (noise kondisi nyata R1/R2: lock putus-sambung + lompatan garis di tikungan, DR noise ×0.5–1.5) +
`lost_mode="resume"`. Lock hilang ≥ 8 frame membuat mobil diam (v = 0, setir ditahan; `go = lost < 8` di `stanley_field.py`).
Mobil jalan lagi saat lock kembali dengan ramp kecepatan diulang, dan reward progres 0 selama diam. Episode gagal bila diam
> 3 s, dengan `fail_penalty` + `c_term` yang sama seperti kegagalan lama. Frame diam tetap dihitung sebagai frame tanpa lock
di cost FOV. Preset lama identik (`car` dan `car_n2` diuji sama sebelum/sesudah).

Validasi Stanley k = 1 di car_n3 (`results/car/noise_dec/costs_car_n3.json`, `sim_n3.json`):

| | gagal | berhenti per run | J_C | d_L = 0.95 × J_C |
|---|---|---|---|---|
| distribusi training (300 episode) | 2 % | 1.25 (0: 50 %, 1: 21 %, 2: 12 %, ≥3: 18 %) | 147.75 ± 94.0 | **140.37** |
| lintasan nyata (100 seed noise) | 0 % | 0.81 (0: 50 %) | – | – |
| mobil R2 (4 run, cahaya redup) | – | 1 / 0 / 8 / 1 | – | – |

Stanley gagal 2 % (< 25 %), jadi training dilanjutkan.

**`--caps-sigma` per komponen** (fitur baru; 1 nilai = perilaku lama, dan training singkat terbukti identik).
Nilainya diambil dari sd per frame log Stanley R2 (jendela 0.5–9 s, pasangan frame lock), dalam satuan observasi v3:
he/(π/4) = 0.0661 (2.97°), α/30° = 0.0500 (1.50°), cte/0.10 = 0.1215 (1.21 cm). δ_sent, a_prev, v = 0, karena ketiganya
state internal tanpa noise ukur. Ini sd dari BEDA per frame, yaitu skala perubahan observasi antar frame yang memang
harus diredam oleh CAPS spasial.

**Patch deploy `rl.reset()` sebelum armed** (`deploy/stanley_field_rl.patch`, `pi_patch_rl_roi_delay.patch`, dan patch tambahan
`stanley_field_rl_reset.patch` untuk Pi yang sudah dipatch). Semua `patch --dry-run` bersih pada `pi_code` dan
`stanley_field_v5`, dan `tools/pi_dryrun.py` pada video run identifikasi berjalan tanpa error.
**Temuan:** `rl.reset()` saja tidak menghilangkan rayapan selama hitungan mundur, karena `last_delta_sent` (keluaran RateLimiter,
yang saat belum armed tidak dikirim ke servo) tetap diumpan balik. Simulasi 3 s diam pada CTE −2.5 cm:

| policy | tanpa reset | `rl.reset()` tiap frame | `rl.reset()` + `last_delta_sent = 0` |
|---|---|---|---|
| caps_s5 | −7.32° | −6.78° | −4.82° (= frame pertama) |
| opt_a_s2 | −21.28° | −6.14° | −3.29° (= frame pertama) |

**Diterapkan (disetujui):** blok `if rl is not None and not armed:` sekarang berisi `rl.reset()`, `last_delta_sent = 0.0`,
dan `steer_rl.reset(0.0)` (method `RateLimiter.reset` ada di `controllers.py` v5, dan file itu tidak diubah).
- Uji gain statis versi deploy (`tools/static_gain.py --unarmed --steps 90`): opt_a_s2 tetap −3.29° (−2.5 cm) dan caps_s5
  tetap −4.82° selama 90 frame, dengan rentang 0.000°.
- Dry-run kode Pi pada video run identifikasi, opt_a_s2, `--auto-start 3` (90 frame belum armed): `delta_cmd` versi lama
  0.34 → 7.71°, versi baru tetap 0.34°.
- Jalur Stanley identik: dry-run Stanley deterministik memberi `log.csv` yang sama byte demi byte antara kode Pi ASLI,
  deploy commit sebelumnya, dan deploy baru. Patch tambahan `stanley_field_rl_reset.patch` hanya menambah baris
  (0 baris dihapus).
- `patch --dry-run` bersih: patch penuh dan patch ROI pada `pi_code` / `stanley_field_v5` bersih, dan patch tambahan pada
  Pi dengan patch RL lama (hasilnya identik dengan v5 bersih + patch penuh baru).
