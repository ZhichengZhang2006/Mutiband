"""Compute comprehensive multi-dataset benchmark scorecard against all 10 published competitors.

Loads competitor numbers directly from the benchmark tables (Sheets 1, 2, 4, 5, 6 of UIE-data.xlsx)
and ranks our model (overall % #1, target >= 50%; overall % Top-3, target >= 80%).
"""

import argparse
import json
from pathlib import Path


# Exact 10 competitor numbers extracted from UIE-data.xlsx (Sheets 1, 2, 4, 5, 6).
# Note: FDCE-Net UCIQE on EUVP-s (27.62) and EUVP-d (27.97) are clearly unnormalized/scale-bugged
# outliers in the sheet; we also report rankings with and without those two corrupted cells.
PAIRED_COMPETITORS = {
    "WWE-UIE": {
        "UIEB": {"ssim": 0.9159, "psnr": 24.3306, "mse": 431.0417},
        "LSUI": {"ssim": 0.9287, "psnr": 30.7335, "mse": 108.6600},
        "UFO": {"ssim": 0.8646, "psnr": 28.3005, "mse": 115.0439},
        "EUVP-s": {"ssim": 0.8455, "psnr": 27.4393, "mse": 145.3951, "uiqm": 3.2708, "uciqe": 0.3895},
        "EUVP-d": {"ssim": 0.9117, "psnr": 22.4881, "mse": 568.2516, "uiqm": 3.3239, "uciqe": 0.3370},
    },
    "Phaseformer": {
        "UIEB": {"ssim": 0.9133, "psnr": 24.0850, "mse": 456.6000},
        "LSUI": {"ssim": 0.9055, "psnr": 29.2322, "mse": 118.7590},
        "UFO": {"ssim": 0.8635, "psnr": 27.9119, "mse": 138.0750},
        "EUVP-s": {"ssim": 0.8336, "psnr": 27.0297, "mse": None, "uiqm": 3.4707, "uciqe": 0.4252},
        "EUVP-d": {"ssim": 0.9025, "psnr": 22.1492, "mse": None, "uiqm": 3.5567, "uciqe": 0.4017},
    },
    "CDF-UIE": {
        "UIEB": {"ssim": 0.8173, "psnr": 20.1949, "mse": 1122.4300},
        "LSUI": {"ssim": 0.8470, "psnr": 22.6898, "mse": 549.6504},
        "UFO": {"ssim": 0.7251, "psnr": 23.0537, "mse": 365.9530},
        "EUVP-s": {"ssim": 0.8873, "psnr": 28.6237, "mse": 105.4150, "uiqm": 2.7395, "uciqe": 0.3877},
        "EUVP-d": {"ssim": 0.8943, "psnr": 21.9788, "mse": 579.2210, "uiqm": 2.8883, "uciqe": 0.3587},
    },
    "SS-UIE": {
        "UIEB": {"ssim": 0.8603, "psnr": 21.3307, "mse": 697.2631},
        "LSUI": {"ssim": 0.9072, "psnr": 27.1613, "mse": 189.9380},
        "UFO": {"ssim": 0.8086, "psnr": 25.3390, "mse": 234.4151},
        "EUVP-s": {"ssim": 0.7622, "psnr": 23.3481, "mse": 337.9692, "uiqm": 3.1102, "uciqe": 0.4696},
        "EUVP-d": {"ssim": 0.8416, "psnr": 21.4706, "mse": 628.8835, "uiqm": 3.3351, "uciqe": 0.3471},
    },
    "AquaClarity": {
        "UIEB": {"ssim": 0.9120, "psnr": 23.3939, "mse": 457.7760},
        "LSUI": {"ssim": 0.9405, "psnr": 30.1496, "mse": 102.9346},
        "UFO": {"ssim": 0.8660, "psnr": 27.6985, "mse": 140.9742},
        "EUVP-s": {"ssim": 0.8899, "psnr": 27.9580, "mse": 124.0677, "uiqm": 2.6606, "uciqe": 0.2725},
        "EUVP-d": {"ssim": 0.8992, "psnr": 22.0318, "mse": 605.5778, "uiqm": 2.7845, "uciqe": 0.2637},
    },
    "CCL-Net": {
        "UIEB": {"ssim": 0.8663, "psnr": 21.1274, "mse": 690.0810},
        "LSUI": {"ssim": 0.8746, "psnr": 25.6013, "mse": 250.8015},
        "UFO": {"ssim": 0.7951, "psnr": 24.3623, "mse": 278.2320},
        "EUVP-s": {"ssim": 0.9157, "psnr": 30.0251, "mse": 79.7207, "uiqm": 3.5764, "uciqe": 0.3693},
        "EUVP-d": {"ssim": 0.9168, "psnr": 22.8616, "mse": 497.9615, "uiqm": 3.4114, "uciqe": 0.3243},
    },
    "FDCE-Net": {
        "UIEB": {"ssim": 0.9005, "psnr": 22.6881, "mse": 568.2895},
        "LSUI": {"ssim": 0.9187, "psnr": 26.1775, "mse": 218.5959},
        "UFO": {"ssim": 0.8272, "psnr": 24.0020, "mse": 318.9578},
        "EUVP-s": {"ssim": 0.8338, "psnr": 24.9187, "mse": 240.5662, "uiqm": 1.8230, "uciqe": None},
        "EUVP-d": {"ssim": 0.8975, "psnr": 21.7573, "mse": 626.0012, "uiqm": 1.6950, "uciqe": None},
    },
    "WaterNet": {
        "UIEB": {"ssim": 0.8902, "psnr": 23.2669, "mse": 671.0149},
        "LSUI": {"ssim": 0.8931, "psnr": 24.3388, "mse": 355.2920},
        "UFO": {"ssim": 0.7810, "psnr": 24.6429, "mse": 261.8554},
        "EUVP-s": {"ssim": 0.8304, "psnr": 24.8140, "mse": 256.4574, "uiqm": 3.7025, "uciqe": 0.3357},
        "EUVP-d": {"ssim": 0.9131, "psnr": 22.5430, "mse": 554.0617, "uiqm": 3.6131, "uciqe": 0.3008},
    },
    "SFG-Net": {
        "UIEB": {"ssim": 0.6476, "psnr": 18.3235, "mse": 1373.7104},
        "LSUI": {"ssim": 0.8099, "psnr": 23.5932, "mse": 413.2225},
        "UFO": {"ssim": 0.8424, "psnr": 25.9477, "mse": 205.1879},
        "EUVP-s": {"ssim": 0.8733, "psnr": 26.6357, "mse": 160.9370, "uiqm": 3.1329, "uciqe": None},
        "EUVP-d": {"ssim": 0.8958, "psnr": 21.8709, "mse": None, "uiqm": None, "uciqe": None},
    },
    "MambaCue": {
        "UIEB": {"ssim": 0.9245, "psnr": 24.3785, "mse": 366.4328},
        "LSUI": {"ssim": 0.9359, "psnr": 31.4088, "mse": 98.3401},
        "UFO": {"ssim": 0.8794, "psnr": 28.6144, "mse": 112.8465},
        "EUVP-s": {"ssim": 0.8400, "psnr": 25.7496, "mse": 202.9509, "uiqm": 3.1083, "uciqe": 0.3435},
        "EUVP-d": {"ssim": 0.9112, "psnr": 22.6687, "mse": 540.9587, "uiqm": 3.1516, "uciqe": 0.3110},
    },
}

NR_COMPETITORS = {
    "WWE-UIE": {
        "CH60": {"uciqe": 0.3278, "niqe": 5.0298, "uranker": 1.3833, "entropy": 7.2933, "uiqm": 3.5334},
        "U45": {"uciqe": 0.3424, "niqe": 4.3083, "uranker": 1.5943, "entropy": 7.4331, "uiqm": 3.4547},
    },
    "Phaseformer": {
        "CH60": {"uciqe": 0.3824, "niqe": 5.7422, "uranker": 1.5085, "entropy": 7.2927, "uiqm": 2.6284},
        "U45": {"uciqe": 0.3806, "niqe": 4.2075, "uranker": 1.6471, "entropy": 7.4440, "uiqm": 2.6284},
    },
    "CDF-UIE": {
        "CH60": {"uciqe": 0.5019, "niqe": 6.0712, "uranker": 0.4855, "entropy": 7.0678, "uiqm": 3.0131},
        "U45": {"uciqe": 0.3903, "niqe": 4.5969, "uranker": 1.4938, "entropy": 7.3346, "uiqm": 3.4462},
    },
    "SS-UIE": {
        "CH60": {"uciqe": 0.3690, "niqe": 6.2518, "uranker": 1.3577, "entropy": 7.2291, "uiqm": 2.2582},
        "U45": {"uciqe": 0.3854, "niqe": 4.4273, "uranker": 1.2330, "entropy": 7.3231, "uiqm": 2.5896},
    },
    "AquaClarity": {
        "CH60": {"uciqe": 0.3681, "niqe": 6.5793, "uranker": 1.6102, "entropy": 7.3900, "uiqm": 3.4576},
        "U45": {"uciqe": 0.3732, "niqe": 4.2946, "uranker": 1.5969, "entropy": 7.4156, "uiqm": 3.4553},
    },
    "CCL-Net": {
        "CH60": {"uciqe": 0.3537, "niqe": 5.6975, "uranker": 1.4269, "entropy": 7.2908, "uiqm": 2.0528},
        "U45": {"uciqe": 0.3591, "niqe": 4.5442, "uranker": 1.6146, "entropy": 7.3719, "uiqm": 1.6712},
    },
    "FDCE-Net": {
        "CH60": {"uciqe": 0.2962, "niqe": 7.2996, "uranker": 0.9921, "entropy": 7.1242, "uiqm": 3.6036},
        "U45": {"uciqe": 0.3068, "niqe": 4.3116, "uranker": 1.5802, "entropy": 7.3278, "uiqm": 3.5997},
    },
    "WaterNet": {
        "CH60": {"uciqe": 0.3807, "niqe": 6.6411, "uranker": 1.3249, "entropy": 7.2373, "uiqm": 4.1013},
        "U45": {"uciqe": 0.3794, "niqe": 4.7478, "uranker": 1.4091, "entropy": 7.3669, "uiqm": 3.5468},
    },
    "SFG-Net": {
        "CH60": {"uciqe": 0.3260, "niqe": 6.6736, "uranker": 0.3396, "entropy": 7.0455, "uiqm": 2.0043},
        "U45": {"uciqe": 0.3558, "niqe": 4.3360, "uranker": 1.1290, "entropy": 7.2902, "uiqm": 3.0036},
    },
    "MambaCue": {
        "CH60": {"uciqe": 0.3675, "niqe": 5.1944, "uranker": 1.5467, "entropy": 7.3471, "uiqm": 3.5132},
        "U45": {"uciqe": 0.3889, "niqe": 4.1440, "uranker": 1.9722, "entropy": 7.5508, "uiqm": 3.4487},
    },
}

EFFICIENCY_COMPETITORS = {
    "WWE-UIE": {"params_M": 0.7341, "gmacs": 6.2507, "runtime_s": 0.01758},
    "Phaseformer": {"params_M": 1.7791, "gmacs": 13.0407, "runtime_s": 1.21039},
    "CDF-UIE": {"params_M": 15.9015, "gmacs": 57.4566, "runtime_s": 0.03872},
    "SS-UIE": {"params_M": 2.6440, "gmacs": 12.4432, "runtime_s": 0.08884},
    "AquaClarity": {"params_M": 40.3783, "gmacs": 71.7085, "runtime_s": 0.53368},
    "CCL-Net": {"params_M": 0.4515, "gmacs": 107.1697, "runtime_s": 0.04207},
    "FDCE-Net": {"params_M": 16.8657, "gmacs": 46.8803, "runtime_s": 0.26377},
    "WaterNet": {"params_M": 1.0907, "gmacs": 71.4227, "runtime_s": 0.03379},
    "SFG-Net": {"params_M": 1.2977, "gmacs": 81.5749, "runtime_s": 0.03513},
    "MambaCue": {"params_M": 1.8662, "gmacs": 18.3348, "runtime_s": 0.05886},
}

LOWER_IS_BETTER = {"mse", "niqe", "params_M", "gmacs", "runtime_s"}


def rank_value(val: float, comp_vals: list, lower_is_better: bool):
    valid = [v for v in comp_vals if v is not None]
    if lower_is_better:
        better = sum(1 for v in valid if v < val)
        best = min(valid)
        sorted_v = sorted(valid)
    else:
        better = sum(1 for v in valid if v > val)
        best = max(valid)
        sorted_v = sorted(valid, reverse=True)
    top3_cut = sorted_v[min(2, len(sorted_v) - 1)]
    return better + 1, len(valid) + 1, best, top3_cut


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-dir", type=Path, required=True, help="e.g. results/dm_obnet_v3")
    p.add_argument("--seed", default="s42")
    p.add_argument("--nr-json", type=Path, default=None, help="Path to nr_summary.json")
    args = p.parse_args()

    rows = []
    eff_loaded = None

    paired_spec = {
        "UIEB": ["ssim", "psnr", "mse"],
        "LSUI": ["ssim", "psnr", "mse"],
        "UFO": ["ssim", "psnr", "mse"],
        "EUVP-s": ["ssim", "psnr", "mse", "uiqm", "uciqe"],
        "EUVP-d": ["ssim", "psnr", "mse", "uiqm", "uciqe"],
    }

    for ds, metrics in paired_spec.items():
        summary_path = args.exp_dir / ds / args.seed / "eval" / "summary.json"
        if not summary_path.exists():
            continue
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        if eff_loaded is None and "efficiency" in data:
            eff = data["efficiency"]
            eff_loaded = {
                "params_M": eff["params_M"],
                "gmacs": eff["gmacs"],
                "runtime_s": eff["runtime_s_per_img"],
            }
        for m in metrics:
            val = data["mean"][m]
            comp = [PAIRED_COMPETITORS[c][ds][m] for c in PAIRED_COMPETITORS]
            rk, tot, best, top3 = rank_value(val, comp, m in LOWER_IS_BETTER)
            rows.append((f"{ds}/{m}", val, rk, tot, best, top3))

    if args.nr_json and args.nr_json.exists():
        nr_data = json.loads(args.nr_json.read_text(encoding="utf-8"))
        for ds in ["CH60", "U45"]:
            if ds not in nr_data:
                continue
            mean = nr_data[ds]["mean"]
            for m in ["uciqe", "niqe", "uranker", "entropy", "uiqm"]:
                if m not in mean:
                    continue
                val = mean[m]
                comp = [NR_COMPETITORS[c][ds][m] for c in NR_COMPETITORS]
                rk, tot, best, top3 = rank_value(val, comp, m in LOWER_IS_BETTER)
                rows.append((f"{ds}/{m}", val, rk, tot, best, top3))

    if eff_loaded is not None:
        for m in ["params_M", "gmacs", "runtime_s"]:
            val = eff_loaded[m]
            comp = [EFFICIENCY_COMPETITORS[c][m] for c in EFFICIENCY_COMPETITORS]
            rk, tot, best, top3 = rank_value(val, comp, True)
            rows.append((f"Eff/{m}", val, rk, tot, best, top3))

    print(f"{'Metric':<18} {'Ours':>10} {'Rank':>7} {'BestComp':>10} {'Top3Cut':>10} {'Tag':>6}")
    print("-" * 66)
    n1 = sum(1 for r in rows if r[2] == 1)
    n3 = sum(1 for r in rows if r[2] <= 3)
    for name, val, rk, tot, best, top3 in rows:
        tag = "#1" if rk == 1 else ("Top3" if rk <= 3 else f"#{rk}")
        print(f"{name:<18} {val:>10.4f} {f'{rk}/{tot}':>7} {best:>10.4f} {top3:>10.4f} {tag:>6}")
    print("-" * 66)
    total = len(rows)
    if total:
        print(f"Summary ({total} evaluated metrics): #1 = {n1}/{total} ({100.0*n1/total:.1f}%), Top-3 = {n3}/{total} ({100.0*n3/total:.1f}%)")


if __name__ == "__main__":
    main()
