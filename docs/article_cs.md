# Od pomalého Pythonu k 9 000 FPS na Ascend 910C: Nativní diferencovatelný 3D rasterizér v Ascend C (`ascend-diffrast v0.1.0`)

> **Shrnutí:** Nahrazením Python/PyTorch smyček nativními AI Vector SIMD kernely v **Ascend C** (`CANN 9.0.0`, `Ascend 910C`, 32 AI Vector jader) jsme zrychlili 3D rasterizaci při `1024×1024` na **`0,111 ms`** (**`90,72 µs`** na čipu, **`73,4 %` AI Vector SIMD vytížení** dle `msprof`, **`43,4×`** end-to-end / **`52,9×`** on-chip zrychlení proti skalárnímu Ascend C). Přidáním AABB tile cullingu běží `1 024` trojúhelníků při `512×512` za **`1,444 ms`** (~692 FPS, **`12,1×`** zrychlení při 0 neshodách). Celý diferencovatelný 3D krok (`rasterize + interpolate + antialias` forward i backward) zabere na čipu **`264,74 µs`** a přes zero-copy `pybind11` + `torch_npu` binding je dostupný přímo přes `import ascend_diffrast`.

---

## 1. Proč nestačil PyTorch na GPU ani NPU

Při prvním srovnání (`E-COLAB-01` na NVIDIA Tesla T4 a Blok B v1 na Huawei Ascend 910C) jsme narazili na zásadní, ale často přehlížený efekt: referenční implementace diferencovatelné rasterizace napsaná v Pythonu/PyTorchi s dlaždicovými smyčkami byla na akcelerátoru **3,6× až 6,6× pomalejší než na obyčejném CPU**:

- **CPU baseline (`16×16` / `32×32`):** `3,84 / 1,61 ms` a `6,39 / 3,45 ms` (fwd / bwd)
- **NVIDIA Tesla T4 (`16×16` / `128×128`):** `20,74 / 10,60 ms` a `117,49 / 95,64 ms`
- **Ascend 910C PyTorch baseline (`16×16` / `32×32`):** `24,55 / 8,62 ms` a `35,48 / 16,18 ms`

Příčinou nebyl nedostatek FLOPs na akcelerátoru, ale **režie Python dispatchu a host–device synchronizací** při drobných operacích nad každým trojúhelníkem. Podle naší výzkumné zásady (*nejprve výpočet eliminuj, pak zjednoduš a teprve potom zrychluj*) jsme proto odstranili Python z horké cesty úplně a napsali celý pipeline v čistém C++17 + Ascend C.

---

## 2. Vývoj ve čtyřech krocích: Scalar → SIMD → AABB Culling → Plná 3D diferenciace

### 2.1 Skalární Ascend C (`rasterize_kernel.cpp`)
První nativní Ascend C kernel přenesl rasterizaci na 32 AI Vector jader `Ascend 910C` s přesnou shodou proti CPU FP64 orákulu (`0` neshod `triangle ID`, `max_abs_error = 1.0e-07`). Při `512×512` dosáhl `1,22 ms` (>817 FPS), ale profilování přes `msprof --aic-metrics=PipeUtilization` odhalilo tvrdou pravdu:
- `aiv_scalar_ratio = 99,7 %` (při `1024×1024`),
- **`aiv_vec_ratio = 0,0 %`** — běželi jsme čistě po skalární pipeline a AI Vector SIMD jednotka stála ladem.

### 2.2 Plná AI Vector SIMD vektorizace (`rasterize_simd_kernel.cpp`)
Přechodem na Structure-of-Arrays layout `[4, H*W]` a `SIMD_TILE = 512` (8× 256B vektorových opakování) s instrukcemi `AscendC::Adds`, `Muls`, `Sub`, `Add`, `Div`, `Abs`, `CompareScalar`, `Compare`, `And`, `Select` a `Duplicate` se profil čipu dramaticky otočil:

| Rozlišení | Scalar Ascend C (ms) | SIMD Ascend C (ms) | Zrychlení (e2e) | On-chip `msprof` (`1024×1024`) |
|---:|---:|---:|---:|---|
| `64×64` | `0,0391` | `0,0237` | `1,65×` | — |
| `128×128` | `0,0958` | **`0,0238`** | **`4,02×`** | — |
| `256×256` | `0,3218` | **`0,0266`** | **`12,12×`** | — |
| `512×512` | `1,2209` | **`0,0448`** | **`27,24×`** | `25,68 µs` (`aiv_vec_ratio = 68,1 %`) |
| `1024×1024` | `4,8160` | **`0,1110`** | **`43,37×`** | **`90,72 µs`** (**`52,85×`**, **`aiv_vec_ratio = 73,4 %`**) |

### 2.3 AABB Tile Culling + dávkování v UB (`16..1024` trojúhelníků při `512×512`)
Aby kernel škáloval na reálné 3D scény bez nafukování Unified Bufferu (UB), načítá trojúhelníky po dávkách `64` (konstantní `4 KB` UB) a pro každý 512-pixelový tile provádí 4-porovnávací AABB test před spuštěním SIMD výpočtu:

| Trojúhelníků (`512×512`) | Brute-force SIMD (ms) | AABB-culled SIMD (ms) | Zrychlení cullingem | Neshody vs. brute-force |
|---:|---:|---:|---:|---:|
| `16` | `0,3032` | **`0,1327`** | **`2,29×`** | `0` |
| `64` | `1,1222` | **`0,2589`** | **`4,33×`** | `0` |
| `256` | `4,3973` | **`0,5837`** | **`7,53×`** | `0` |
| `1024` | `17,4998` | **`1,4439`** (~692 FPS) | **`12,12×`** | `0` |

### 2.4 Plná 3D diferenciace (`dL/dpos`, `antialias`) + `pybind11` / `torch_npu`
Doplnili jsme analytický `rasterize_backward_kernel.cpp` (perspektivní řetězové pravidlo pro `dL/d(x, y, w)` z `dL/du, dL/dv`), `interpolate_simd_kernel.cpp` a race-free siluetový `antialias_simd_kernel.cpp` (3-řádkové UB okno).

- **Offline CPU FP64 orákulum:** odchylka kombinovaného `dL/dpos (x, y, w)` proti central finite-diff = **`0.00000000`** (`< 1e-8`).
- **`msprof` na `Ascend 910C` (8-trojúhelníkový 3D oktaedr se Z-bufferem, `128×128`):**
  - Forward on-chip: `rasterize_simd` (`15,80 µs`) + `interpolate_fwd` (`12,14 µs`) + `antialias_fwd` (`81,26 µs`) = **`109,20 µs`**
  - Backward on-chip: `antialias_bwd` (`95,82 µs`) + `interpolate_bwd` (`22,52 µs`, `vec 47,8 %`) + `rasterize_bwd` (`37,20 µs`, **`vec 54,2 %`**) = **`155,54 µs`**
  - **Celý diferencovatelný 3D krok na čipu: `264,74 µs` (~3 777 kroků/s).**
- **Python + `torch_npu` (`import ascend_diffrast`):**
  - 80-kroková optimalizace 8-trojúhelníkového 3D oktaedru přes `torch.optim.Adam([pos])` přímo na `npu:0`: MSE loss `0,033900 → 0,000106` (**pokles `320×`**).
  - End-to-end latence z Pythonu (`rasterize + interpolate + antialias`, fwd / bwd na stejném čipu `Ascend 910C`): `32×32`: **`3,57 / 3,77 ms`** (`9,9×` fwd / `4,3×` bwd oproti starému PyTorch/NPU baseline), `128×128`: **`2,81 / 4,54 ms`**, `512×512`: **`4,44 / 3,76 ms`**.

---

## 3. Dvě praktické hardwarové lekce pro vývojáře v Ascend C + `torch_npu`

1. **`AscendC::PipeBarrier<PIPE_ALL>()` mezi `MTE2` a `Scalar`/`Vector`:**
   Pokud načítáte data přes `DataCopy` do `TBuf` (mimo `TQue` EnQue/DeQue) a následně z nich čtete skalárně přes `GetValue()`, na `Ascend910_9362` může `Scalar` pipeline předběhnout asynchronní `MTE2` přenos a přečíst neinicializovaná data v UB. Explicitní `AscendC::PipeBarrier<PIPE_ALL>()` po `DataCopy` a před výstupním `EnQue` problém zcela eliminuje.
2. **`c10_npu::getCurrentNPUStream(...).stream(true)` v `torch_npu 2.7.1`:**
   `torch_npu` používá na hostu asynchronní dispatch frontu. Volání `.stream(false)` vrátí raw `aclrtStream` bez vyprázdnění této host fronty, takže váš Ascend C kernel může v `aclrtStream` předběhnout předchozí `torch::zeros` nebo `torch.stack`. Volání `.stream(true)` (výchozí) vyprázdní pouze host-side frontu do `aclrtStream` bez CPU–NPU synchronizační bariéry a zajistí 100% korektní pořadí operací.

---

## 4. Limity verze `v0.1.0` a plán pro `v0.2.0`

- `v0.1.0` zatím neobsahuje diferencovatelný texturovací sampler (`texture`) ani výstup obrazovkových derivací barycentrických souřadnic (`rast_db`).
- `antialias_fwd` / `antialias_bwd` v `v0.1.0` používá 3-řádkové UB okno se skalárním průchodem hran (`81 / 96 µs` on-chip při `128×128`); pro `v0.2.0` je připravená SIMD pre-filtrace hran (`Compare(id_cur != id_nbr)`), která stlačí i antialiasing pod `20 µs`.
