# KONU-16-NOROBILIM-VERI — Calisma 97 Bulgular ve Dogrulama Raporu (Makale #9 Adayi)
## Memeli Gorsel Korteksi 1,350-Noronlu EM Kolonunda Aksonal Kalibre Iletim Suresi, LCA Govde/Miyelin Iptali, Postsinaptik Dendritik Jeodezik Mesafe ve Pre+Post Yol Kovaryansi (Zenodo Makale #2 / 10.5281/zenodo.25047234 Sinirlilik #2, #6, #7, #9 Cozumlemesi)

- **Tarih / Yuva:** `2026-12-11` / `web_gemini` (`0.00 USD`, sifir `ASCII-36`)
- **On-Kayit (Pre-Registration):** `ON_ANALIZ_PLANI.md` (`2026-12-11T14:22:00Z`, analiz kosulmadan once kilitlendi; SHA-256: `fc680fe2faeb57055bc5c1d5c06a41607b4da0d297692569238f4f8dea3635b3`)
- **Birincil Veri Kaynaklari ve Ham SHA-256 Ozetleri (`CC BY 4.0`):**
  1. Schneider-Mizell et al. (2025, *Nature* 640:448-458, `doi:10.1038/s41586-024-07780-8`; Zenodo `doi:10.5281/zenodo.16905603`):
     - `cell_types.csv`: `3a583948142580730ace60fabf1a3cc29c8a4736ad07859c41c99e0e93745397`
     - `inhibitory_synapses_onto_column.csv` (`80,114` sinaps): `c5343982449d91f912252e614d86e7151f06b9156d29d939cdc88edb6e2e1efe`
     - `skeletons_swc.zip` (`1,350` yuklenen kolon SWC iskeleti, `1 um` dugum araligi ve EM esdeger-silindir yaricapi `r`): `3067176c01814160fa0b3a290bb61ba016405b182a791efe52329e080728dda8`
  2. The MICrONS Consortium (2025, *Nature* 640:435-447, `doi:10.1038/s41586-025-08790-w`, `v1412`): `vortex_manual_myelination_v0_v1412.parquet` ve `nucleus_detection_v0_v1412.parquet`.
  3. Bagli Ana On-Baski: Albayrak (2026, Zenodo `doi:10.5281/zenodo.25047234`).

## 1. Veri Kalite Kontrolu ve Koordinat Cercevesi Dogrulamasi `[OLCUM]`
- Pia-hizali mikrometre koordinatlari ile `4x4x40 nm` voksel koordinatlari arasindaki afin donusum maksimum kalintisi **`6.98e-11 um` (`0.07` pikometre)** duzeyindedir.
- `80,114` inhibitor sinapstan **`75,909` sinaps (`%94.75`)** hem presinaptik akson SWC agacina (medyan mesafe **`0.411 um`**) hem postsinaptik somatodendritik SWC agacina (medyan mesafe **`0.516 um`**) `<= 5.0 um` icinde cift-tarafli eslesmistir (`15,207` adet `k >= 2` coklu-sinaptik baglanti, `6,304` adet `k >= 4` yuksek cokluluklu baglanti).

## 2. On-Kayitli 5 Birincil Hipotez Sonuclari (`Holm-Bonferroni m = 5`, `5 / 5` Anlamli) `[OLCUM][HESAP]`

| Hipotez | Cozulen Makale #2 Siniri | Birincil Istatistik ve Etki Buyuklugu | Ham `p` | `p_Holm5` | Karar |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** | Sinirlilik #2a & #6 (`Kalibre gecikmesi & 4 otomatik / 4 manuel sinif`) | `log2 D_tau,cal` uzerinde `beta_{log2 D_E} = 0.7665` (`t_161 = 72.07`); `4` M-tipi tekil `R^2` payi **yuzde 98.09 coker** (`0.1061 -> 0.0020`); `DTC/PTC` **`2.23x -> 1.07x`**, manuel `MC/BC` **`2.27x -> 1.06x`** (`p = 0.0503` NS) | `1.94e-124` | **`9.68e-124`** | **DOGRULANDI** |
| **H2** | Kapanis Testi (`Ayni akson kardes vs kardes-olmayan gecikme & dal kalibresi`) | `144` ara noronda kardes/kardes-olmayan kalibre-gecikme orani **`0.972`** (`CI 0.941-1.004`, medyan **`0.9985`**, `PTC 0.990`, `DTC 0.980`), `+-10%` TOST esdeger; `111,772` asimetrik `LCA` catallanmasinda uzun-kisa dal yaricap farki **`+0.0052 um` (`PTC +1.3 nm`)** | `3.28e-6` | **`6.57e-6`** | **DOGRULANDI** |
| **H3** | Sinirlilik #2b (`LCA ortak govde miyelin iptali & catallanma gecikmesi`) | Akson yolunun **yuzde 41.5** kismi (`84.9 um`; `PTC %42.9`, `ITC %57.0`) `LCA_pre` ustunde ortak govdedir ve `|tau_a - tau_b|` farkinda sadelesir; `4x` proksimal miyelin + `+30 us/catallanma` altinda duzeltilmis `DTC/PTC = 1.087x` (`+-15%` TOST esdeger) | `0.0385` | **`0.0385`** | **DOGRULANDI** |
| **H4** | Sinirlilik #7 (`3B Oklid D_E vs postsinaptik dendritik agac jeodezigi D_L,post`) | Ayni modelde dis-uzay `beta_{log2 D_E} = 0.6786` (`p = 3.10e-50`) hucre-ici dendritik `beta_{log2 D_L,post} = 0.1117` (`p = 3.88e-6`) degerini **`6.1 kat`** asar (`fark = +0.5669`, `t_161 = +10.62`), tum M-tipi farklari sifirlanir (`PTC p = 0.976`) | `2.60e-20` | **`1.04e-19`** | **DOGRULANDI** |
| **H5** | Memeli `k >= 4` Pre+Post toplam yol kovaryansi (`L_pre, L_post`) | `6,304` baglantida (`146` ara noron) `rho_cov = +0.1404` (`CI +0.1055 ile +0.1753`, medyan `+0.1903`, `t_145 = +7.95`; `DTC +0.217`, `PTC +0.062`); negatif gecikme-telafisi (`rho_cov < 0`) reddedilir | `4.85e-13` | **`1.46e-12`** | **DOGRULANDI** |

## 3. Bilimsel Nuanslar ve Sinirliliklar
1. **Terminal Kalibrenin Yuzde 6-7 Gercek Fiziksel Payi:** Saf geometrik yol uzunlugunda `log2 D_E` kontrolu sonrasi `DTC/PTC` orani `0.98x` iken, olculen EM silindir yaricaplari (`PTC` medyan `0.218 um` vs `DTC` `0.171 um`) kalibre-agirlikli varis suresinde kucuk ama gercek bir **`1.07x` (`MC/BC` `1.06x`)** fark birakir; yani ham `2.23x` gecikme farkinin yaklasik **yuzde 92** kismi 3B yerlesimden, **yuzde 8** kismi sepet hucresi uc dallarinin biraz daha kalin olmasindan kaynaklanir. Ancak ayni akson icinde (`H2`) hedefe ozel bir dal kalinlastirmasi yoktur (`PTC` kardes/kardes-olmayan orani `0.990`, uzun-kisa dal farki `+1.3 nm`).
2. **SWC Yaricap ve Kesit Sinirlari:** SWC yaricaplari segment-duzeyi esdeger silindir tahminidir (`< 5 um` kisa segmentlerde gurultuludur), `N = 1` fare gorsel korteks hacmidir ve Ranvier bogumu / iyon kanali yogunlugu dogrudan EM goruntusunden okunamaz.
