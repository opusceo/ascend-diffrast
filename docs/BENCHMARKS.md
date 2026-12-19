# Reproducible checks and timing / 可复现验证和计时

Run from the extracted source after native installation. The lighting probes import installed package modules. Keep the unpacked tests and the installed build at the same revision. Save stdout, the package checksum and the preflight JSON together. Do not use Python optimization flags. Record host load, driver, device and power policy. Reserve a device without other workloads.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python tests/wave5_npu_preflight.py --output preflight.json
python tests/v07_npu.py > direct.log
python tests/v07_ibl_npu.py --batch > ibl.log
```

Require exit zero, preflight PASS and both final PASS markers. The strict suite requires every listed test in tests/native_cases.json, including 13 synthetic FP64 reference vectors, two memory budgets and the original boundary tolerances. The extra lighting probes use deterministic analytic inputs and compare to CPU double precision.

The direct shader benchmark evaluates 65,536 samples, three warm-ups and ten measured iterations. It synchronizes before forward, between forward and backward, and after backward. Report min, median and max separately in milliseconds and peak allocated bytes. The measurement includes host dispatch. It does not time the rasterizer, mesh loading or an end-to-end reconstruction. Historical figures from other workloads cannot be extrapolated to this build.

中文说明：保留原始日志、源码哈希和预检报告。直接光照基准使用 65,536 个采样点，预热 3 次，实测 10 次。分别记录前向和反向耗时（毫秒）的最小值、中位数、最大值及峰值分配字节数。该数据不能代表完整的材质重建速度。
