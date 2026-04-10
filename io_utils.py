import os
import csv
import datetime
import numpy as np


def _to_float(x):
    if x is None:
        return float("nan")
    try:
        arr = np.array(x)
        if arr.size == 0:
            return float("nan")
        return float(arr.reshape(-1)[0])
    except Exception:
        return float("nan")


def _safe_get_float(out, key):
    return _to_float(out[key]) if key in out else float("nan")


def _append_record_csv(csv_path, record, fieldnames):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)


def _ensure_keys(record_dict, keys):
    for k in keys:
        if k not in record_dict:
            record_dict[k] = float("nan")


def _get_per_loss_grad_keys():
    return [
        # data
        "dloss_data_dG_rawvar", "dloss_data_dl_rawvar", "dloss_data_da4_rawvar",

        # GL
        "dloss_GL_dG_rawvar", "dloss_GL_dl_rawvar", "dloss_GL_da4_rawvar",

        # BL elec
        "dloss_BL_elec_dG_rawvar", "dloss_BL_elec_dl_rawvar", "dloss_BL_elec_da4_rawvar",

        # BL mech
        "dloss_BL_mech_dG_rawvar", "dloss_BL_mech_dl_rawvar", "dloss_BL_mech_da4_rawvar",

        # mean stress
        "dloss_mean_stress_dG_rawvar", "dloss_mean_stress_dl_rawvar", "dloss_mean_stress_da4_rawvar",

        # stress xx
        "dloss_sxx_dG_rawvar", "dloss_sxx_dl_rawvar", "dloss_sxx_da4_rawvar",

        # stress yy
        "dloss_syy_dG_rawvar", "dloss_syy_dl_rawvar", "dloss_syy_da4_rawvar",

        # gamma
        "dloss_gamma_dG_rawvar", "dloss_gamma_dl_rawvar", "dloss_gamma_da4_rawvar",
    ]


def _build_fetches_once(model):
    """
    Build fetch dictionaries only once.
    This defines WHAT to fetch from TF, not how to log it.
    """
    if hasattr(model, "_fetches_built_v19"):
        return

    model._fetches_built_v19 = True
    per_loss_grad_keys = _get_per_loss_grad_keys()

    base_out = getattr(model, "results_dir", "History/results")
    os.makedirs(os.path.join(base_out, "record"), exist_ok=True)
    model._log_csv_path_merged = os.path.join(base_out, "record", "training_log_all_phases.csv")

    def _get(name):
        return getattr(model, name, None)

    # -----------------------------
    # Step 1: NN + l
    # -----------------------------
    model._fetches_step1 = {
        "loss_total_effective": _get("loss_total_effective1"),

        "w_data_runtime": _get("w_data_runtime"),

        "loss_data_effective": _get("loss_data_effective1"),
        "loss_GL_effective": _get("loss_GL_effective1"),
        "loss_BL_elec_effective": _get("loss_BL_elec_effective1"),
        "loss_BL_mech_effective": _get("loss_BL_mech_effective1"),
        "loss_tasks_effective": _get("loss_tasks_effective"),

        "loss_gamma_effective": _get("loss_gamma_effective1"),
        "loss_mean_stress_effective": _get("loss_mean_stress_effective1"),
        "loss_stress_xx_effective": _get("loss_stress_xx_effective1"),
        "loss_stress_yy_effective": _get("loss_stress_yy_effective1"),

        # raw
        "loss_data_raw": _get("loss_data_raw"),
        "loss_GL_raw": _get("loss_GL_raw1"),
        "loss_BL_elec_raw": _get("loss_BL_elec_raw"),
        "loss_BL_mech_raw": _get("loss_BL_mech_raw"),
        "loss_gamma_raw": _get("loss_gamma_raw"),
        "loss_mean_stress_raw": _get("loss_mean_stress_raw"),
        "loss_stress_xx_raw": _get("loss_stress_xx_raw"),
        "loss_stress_yy_raw": _get("loss_stress_yy_raw"),

        # params
        "G": _get("G"),
        "l": _get("l"),
        "a4": _get("a4"),
        "dloss_total_dG_rawvar": _get("dloss1_drawG"),
        "dloss_total_dl_rawvar": _get("dloss1_drawl"),
        "dloss_total_da4_rawvar": _get("dloss1_drawa4"),

        # optional GN info
        "task_w_norm": _get("task_w_norm"),
        "raw_task_w": _get("raw_task_w"),
        "gradnorm_loss": _get("gradnorm_loss"),

        # gamma
        "gamma_pred": _get("gamma_pred"),
    }
    for k in per_loss_grad_keys:
        model._fetches_step1[k] = _get(k)

    # -----------------------------
    # Step 2: warm up
    # -----------------------------
    model._fetches_step2 = {
        "loss_total_effective": _get("loss_total_effective2"),

        "w_data_runtime": _get("w_data_runtime"),

        "loss_data_effective": _get("loss_data_effective2"),
        "loss_GL_effective": _get("loss_GL_effective2"),
        "loss_BL_elec_effective": _get("loss_BL_elec_effective2"),
        "loss_BL_mech_effective": _get("loss_BL_mech_effective2"),
        "loss_tasks_effective": _get("loss_tasks_effective"),

        "loss_gamma_effective": _get("loss_gamma_effective2"),
        "loss_mean_stress_effective": _get("loss_mean_stress_effective"),
        "loss_stress_xx_effective": _get("loss_stress_xx_effective"),
        "loss_stress_yy_effective": _get("loss_stress_yy_effective"),

        # raw
        "loss_data_raw": _get("loss_data_raw"),
        "loss_GL_raw": _get("loss_GL_raw"),
        "loss_BL_elec_raw": _get("loss_BL_elec_raw"),
        "loss_BL_mech_raw": _get("loss_BL_mech_raw"),
        "loss_gamma_raw": _get("loss_gamma_raw"),
        "loss_mean_stress_raw": _get("loss_mean_stress_raw"),
        "loss_stress_xx_raw": _get("loss_stress_xx_raw"),
        "loss_stress_yy_raw": _get("loss_stress_yy_raw"),

        # params
        "G": _get("G"),
        "l": _get("l"),
        "a4": _get("a4"),
        "dloss_total_dG_rawvar": _get("dloss2_drawG"),
        "dloss_total_dl_rawvar": _get("dloss2_drawl"),
        "dloss_total_da4_rawvar": _get("dloss2_drawa4"),

        # optional GN info
        "task_w_norm": _get("task_w_norm"),
        "raw_task_w": _get("raw_task_w"),
        "gradnorm_loss": _get("gradnorm_loss"),

        # gamma
        "gamma_pred": _get("gamma_pred"),
    }
    for k in per_loss_grad_keys:
        model._fetches_step2[k] = _get(k)

    # -----------------------------
    # Step 3: NN + G + a4 + GN & Step 4: joint
    # -----------------------------
    model._fetches_step34 = {
        "loss_total_effective": _get("loss_total_effective34"),

        "w_data_runtime": _get("w_data_runtime"),

        "loss_data_effective": _get("loss_data_effective"),
        "loss_GL_effective": _get("loss_GL_effective"),
        "loss_BL_elec_effective": _get("loss_BL_elec_effective"),
        "loss_BL_mech_effective": _get("loss_BL_mech_effective"),
        "loss_tasks_effective": _get("loss_tasks_effective"),

        "loss_gamma_effective": _get("loss_gamma_effective"),
        "loss_mean_stress_effective": _get("loss_mean_stress_effective"),
        "loss_stress_xx_effective": _get("loss_stress_xx_effective"),
        "loss_stress_yy_effective": _get("loss_stress_yy_effective"),

        # raw
        "loss_data_raw": _get("loss_data_raw"),
        "loss_GL_raw": _get("loss_GL_raw"),
        "loss_BL_elec_raw": _get("loss_BL_elec_raw"),
        "loss_BL_mech_raw": _get("loss_BL_mech_raw"),
        "loss_gamma_raw": _get("loss_gamma_raw"),
        "loss_mean_stress_raw": _get("loss_mean_stress_raw"),
        "loss_stress_xx_raw": _get("loss_stress_xx_raw"),
        "loss_stress_yy_raw": _get("loss_stress_yy_raw"),

        # params
        "G": _get("G"),
        "l": _get("l"),
        "a4": _get("a4"),
        "dloss_total_dG_rawvar": _get("dloss34_drawG"),
        "dloss_total_dl_rawvar": _get("dloss34_drawl"),
        "dloss_total_da4_rawvar": _get("dloss34_drawa4"),

        # GN-related
        "task_w_norm": _get("task_w_norm"),
        "raw_task_w": _get("raw_task_w"),
        "gradnorm_loss": _get("gradnorm_loss"),
        "ri": _get("ri"),
        "g_target": _get("g_target"),
        "Gi": _get("task_grad_norms"),
        "Gi_base": _get("task_grad_norms_base"),
        "grads_raw_task_w": _get("grads_raw_task_w"),

        # warm-up
        "alpha_warm": _get("alpha_warm_tf"),

        # gamma
        "gamma_pred": _get("gamma_pred"),
    }
    for k in per_loss_grad_keys:
        model._fetches_step34[k] = _get(k)

# -----------------------------
# Step 5: frozen Pz + Net-S(eps0)
# -----------------------------
    model._fetches_step5 = {
        "loss_total_effective": _get("loss_total_effective5"),

        "w_data_runtime": _get("w_data_runtime"),

        "loss_data_effective": None,
        "loss_GL_effective": None,
        "loss_BL_elec_effective": _get("loss_BL_elec_raw_stage5"),
        "loss_BL_mech_effective": _get("loss_BL_mech_raw_stage5"),
        "loss_tasks_effective": None,

        "loss_gamma_effective": None,
        "loss_mean_stress_effective": _get("loss_mean_stress_raw_stage5"),
        "loss_stress_xx_effective": _get("loss_stress_xx_raw_stage5"),
        "loss_stress_yy_effective": _get("loss_stress_yy_raw_stage5"),

        # raw monitor only
        "loss_data_raw": _get("loss_data_raw"),
        "loss_GL_raw": _get("loss_GL_raw"),
        "loss_BL_elec_raw": _get("loss_BL_elec_raw_stage5"),
        "loss_BL_mech_raw": _get("loss_BL_mech_raw_stage5"),
        "loss_gamma_raw": _get("loss_gamma_raw"),
        "loss_mean_stress_raw": _get("loss_mean_stress_raw_stage5"),
        "loss_stress_xx_raw": _get("loss_stress_xx_raw_stage5"),
        "loss_stress_yy_raw": _get("loss_stress_yy_raw_stage5"),

        "G": _get("G"),
        "l": _get("l"),
        "a4": _get("a4"),

        # params frozen in stage5 -> leave these as None unless you define them
        "dloss_total_dG_rawvar": None,
        "dloss_total_dl_rawvar": None,
        "dloss_total_da4_rawvar": None,

        "task_w_norm": None,
        "raw_task_w": None,
        "gradnorm_loss": None,
        "ri": None,
        "g_target": None,
        "Gi": None,
        "Gi_base": None,
        "grads_raw_task_w": None,

        "alpha_warm": _get("alpha_warm_tf"),

        # raw monitor only
        "gamma_pred": _get("gamma_pred"),
    }

def _build_record(model, out, it, elapsed, phase_name, step_mode, k_log=10, monitor_info=None):
    """
    Build one flat logging record from fetched outputs.
    """
    EPS = 1e-12
    per_loss_grad_keys = _get_per_loss_grad_keys()

    # --------------- common fields ---------------
    record = {
        "step": int(it),
        "elapsed_sec": float(elapsed),
        "phase": str(phase_name),
        "step_mode": int(step_mode),

        "loss_total_effective": _safe_get_float(out, "loss_total_effective"),
        "loss_data_effective": _safe_get_float(out, "loss_data_effective"),
        "loss_tasks_effective": _safe_get_float(out, "loss_tasks_effective"),

        "loss_data_raw": _safe_get_float(out, "loss_data_raw"),
        "w_data_runtime": _safe_get_float(out, "w_data_runtime"),

        "G": _safe_get_float(out, "G"),
        "l": _safe_get_float(out, "l"),
        "a4": _safe_get_float(out, "a4"),

        "dloss_total_dG_rawvar": _safe_get_float(out, "dloss_total_dG_rawvar"),
        "dloss_total_dl_rawvar": _safe_get_float(out, "dloss_total_dl_rawvar"),
        "dloss_total_da4_rawvar": _safe_get_float(out, "dloss_total_da4_rawvar"),

        "alpha_warm": _safe_get_float(out, "alpha_warm"),

        "gamma_pred": _safe_get_float(out, "gamma_pred"),
        "loss_gamma_raw": _safe_get_float(out, "loss_gamma_raw"),
        "loss_gamma_effective": _safe_get_float(out, "loss_gamma_effective"),

        "loss_GL_effective": _safe_get_float(out, "loss_GL_effective"),
        "loss_BL_elec_effective": _safe_get_float(out, "loss_BL_elec_effective"),
        "loss_BL_mech_effective": _safe_get_float(out, "loss_BL_mech_effective"),
        "loss_mean_stress_effective": _safe_get_float(out, "loss_mean_stress_effective"),
        "loss_stress_xx_effective": _safe_get_float(out, "loss_stress_xx_effective"),
        "loss_stress_yy_effective": _safe_get_float(out, "loss_stress_yy_effective"),

        "loss_GL_raw": _safe_get_float(out, "loss_GL_raw"),
        "loss_BL_elec_raw": _safe_get_float(out, "loss_BL_elec_raw"),
        "loss_BL_mech_raw": _safe_get_float(out, "loss_BL_mech_raw"),
        "loss_mean_stress_raw": _safe_get_float(out, "loss_mean_stress_raw"),
        "loss_stress_xx_raw": _safe_get_float(out, "loss_stress_xx_raw"),
        "loss_stress_yy_raw": _safe_get_float(out, "loss_stress_yy_raw"),
    }

    # --------------- per-loss gradients ---------------
    for k in per_loss_grad_keys:
        record[k] = _safe_get_float(out, k)

    # --------------- window relative drops ---------------
    for key in ["loss_GL_raw", "loss_BL_elec_raw", "loss_BL_mech_raw"]:
        hist = model._log_state["loss_hist"][key]
        curL = record[key]

        if np.isfinite(curL):
            hist.append(float(curL))
        else:
            hist.append(float("nan"))

        if len(hist) > (k_log + 1):
            hist.pop(0)

        if len(hist) >= (k_log + 1):
            L_old = hist[0]
            rel_drop = (L_old - curL) / (abs(L_old) + EPS)
        else:
            rel_drop = 0.0

        record[f"rel_drop_{key}_k{k_log}"] = float(rel_drop)

    # --------------- GN diagnostics ---------------
    def _set_nan(keys):
        for kk in keys:
            record[kk] = float("nan")

    if "task_w_norm" in out:
        w = np.array(out["task_w_norm"]).reshape(-1)
        for i, wi in enumerate(w):
            record[f"w_task{i}"] = float(wi)
    else:
        _set_nan(["w_task0", "w_task1", "w_task2"])

    if "raw_task_w" in out:
        rw = np.array(out["raw_task_w"]).reshape(-1)
        for i, wi in enumerate(rw):
            record[f"raw_w_task{i}"] = float(wi)
    else:
        _set_nan(["raw_w_task0", "raw_w_task1", "raw_w_task2"])

    record["GNloss"] = _safe_get_float(out, "gradnorm_loss")
    record["gradnorm_loss"] = _safe_get_float(out, "gradnorm_loss")

    if "grads_raw_task_w" in out:
        gr = np.array(out["grads_raw_task_w"]).reshape(-1)
        for i, gi in enumerate(gr):
            record[f"grad_raw_w_task{i}"] = float(gi)
    else:
        _set_nan(["grad_raw_w_task0", "grad_raw_w_task1", "grad_raw_w_task2"])

    if "Gi" in out:
        Gi = np.array(out["Gi"]).reshape(-1)
        for i, gi in enumerate(Gi):
            record[f"Gi_task{i}"] = float(gi)
    else:
        _set_nan(["Gi_task0", "Gi_task1", "Gi_task2"])

    if "Gi_base" in out:
        Gb = np.array(out["Gi_base"]).reshape(-1)
        for i, gi in enumerate(Gb):
            record[f"Gi_base_task{i}"] = float(gi)
    else:
        _set_nan(["Gi_base_task0", "Gi_base_task1", "Gi_base_task2"])

    if "ri" in out:
        ri = np.array(out["ri"]).reshape(-1)
        for i, r in enumerate(ri):
            record[f"ri_task{i}"] = float(r)
    else:
        _set_nan(["ri_task0", "ri_task1", "ri_task2"])

    if "g_target" in out:
        gt = np.array(out["g_target"]).reshape(-1)
        for i, g in enumerate(gt):
            record[f"g_target_task{i}"] = float(g)
    else:
        _set_nan(["g_target_task0", "g_target_task1", "g_target_task2"])

    return record


def _get_fieldnames(model, record, k_log=10):
    preferred_order = [
        "step", "elapsed_sec", "phase", "step_mode",

        "loss_data_raw", "w_data_runtime",
        "loss_GL_raw", "loss_BL_elec_raw", "loss_BL_mech_raw",
        "loss_mean_stress_raw", "loss_stress_xx_raw", "loss_stress_yy_raw",
        "loss_gamma_raw", "loss_gamma_effective", "w_gamma",

        "loss_total_effective", "loss_data_effective",
        "loss_tasks_effective",
        "loss_GL_effective", "loss_BL_elec_effective", "loss_BL_mech_effective",
        "loss_mean_stress_effective", "loss_stress_xx_effective", "loss_stress_yy_effective",

        "gradnorm_loss", "GNloss", "alpha_warm",

        "G", "l", "a4",
        "dloss_total_dG_rawvar", "dloss_total_dl_rawvar", "dloss_total_da4_rawvar",

        "dG", "dl", "da4", "rel_dG", "rel_dl", "rel_da4",

        "w_task0", "w_task1", "w_task2",
        "raw_w_task0", "raw_w_task1", "raw_w_task2",
        "grad_raw_w_task0", "grad_raw_w_task1", "grad_raw_w_task2",

        "gamma_pred",

        "Gi_task0", "Gi_task1", "Gi_task2",
        "Gi_base_task0", "Gi_base_task1", "Gi_base_task2",
        "ri_task0", "ri_task1", "ri_task2",
        "g_target_task0", "g_target_task1", "g_target_task2",

        # per-loss grads: data
        "dloss_data_dG_rawvar", "dloss_data_dl_rawvar", "dloss_data_da4_rawvar",

        # per-loss grads: GL
        "dloss_GL_dG_rawvar", "dloss_GL_dl_rawvar", "dloss_GL_da4_rawvar",

        # per-loss grads: BL elec
        "dloss_BL_elec_dG_rawvar", "dloss_BL_elec_dl_rawvar", "dloss_BL_elec_da4_rawvar",

        # per-loss grads: BL mech
        "dloss_BL_mech_dG_rawvar", "dloss_BL_mech_dl_rawvar", "dloss_BL_mech_da4_rawvar",

        # per-loss grads: mean stress
        "dloss_mean_stress_dG_rawvar", "dloss_mean_stress_dl_rawvar", "dloss_mean_stress_da4_rawvar",

        # per-loss grads: sxx
        "dloss_sxx_dG_rawvar", "dloss_sxx_dl_rawvar", "dloss_sxx_da4_rawvar",

        # per-loss grads: syy
        "dloss_syy_dG_rawvar", "dloss_syy_dl_rawvar", "dloss_syy_da4_rawvar",

        # per-loss grads: gamma
        "dloss_gamma_dG_rawvar", "dloss_gamma_dl_rawvar", "dloss_gamma_da4_rawvar",
    ]
    preferred_order += [
        f"rel_drop_loss_GL_raw_k{k_log}",
        f"rel_drop_loss_BL_elec_raw_k{k_log}",
        f"rel_drop_loss_BL_mech_raw_k{k_log}",
    ]

    for k in preferred_order:
        _ensure_keys(record, [k])

    if not hasattr(model, "_fieldnames_merged"):
        existing = [k for k in preferred_order if k in record]
        extras = [k for k in record.keys() if k not in existing]
        model._fieldnames_merged = existing + extras
    else:
        for k in record.keys():
            if k not in model._fieldnames_merged:
                model._fieldnames_merged.append(k)

    return model._fieldnames_merged


def _print_summary(record, phase_name, step_mode):
    print(
        f"[{phase_name}|mode={step_mode}] Iter {record['step']:>6d} | total={record['loss_total_effective']:.4g}\n"
        f" | data={record['loss_data_effective']:.4g} (raw={record['loss_data_raw']:.4g})"
        f" | w_data={record.get('w_data_runtime', float('nan')):.4g}"
        f" | GL={record['loss_GL_raw']:.4g}"
        f" | BL_elec={record['loss_BL_elec_raw']:.4g}"
        f" | BL_mech={record['loss_BL_mech_raw']:.4g}\n"
        f" | loss_mean_stress_raw={record['loss_mean_stress_raw']:.4g}"
        f" | loss_sxx_raw={record['loss_stress_xx_raw']:.4g}"
        f" | loss_syy_raw={record['loss_stress_yy_raw']:.4g}\n"
        f" | w_GL={record.get('w_task0', float('nan')):.4g}"
        f" | w_elec={record.get('w_task1', float('nan')):.4g}"
        f" | w_mech={record.get('w_task2', float('nan')):.4g}\n"
        f" | G={record['G']:.4g}"
        f" | l={record['l']:.4g}"
        f" | a4={record['a4']:.4g}\n"
        f" | dG={record['dG']:+.2e}"
        f" | dl={record['dl']:+.2e}"
        f" | da4={record['da4']:+.2e}\n"
        f" | dLtot/d(raw):"
        f" dG={record.get('dloss_total_dG_rawvar', float('nan')):+.3e}"
        f" dl={record.get('dloss_total_dl_rawvar', float('nan')):+.3e}"
        f" da4={record.get('dloss_total_da4_rawvar', float('nan')):+.3e}\n"
        f" | relΔG={record['rel_dG']:.2e}"
        f" | relΔl={record['rel_dl']:.2e}"
        f" | relΔa4={record['rel_da4']:.2e}\n"
        f" | GNloss={record['gradnorm_loss']:.3e}"
        f" | alpha_warm={record.get('alpha_warm', float('nan')):.4g}\n"
        f" | gamma_pred={record.get('gamma_pred', float('nan')):.4g}"
        f" | loss_gamma_raw={record.get('loss_gamma_raw', float('nan')):.3e}"
    )


def _print_per_loss_grads(record):
    grad_groups = [
        ("data", "dloss_data"),
        ("GL", "dloss_GL"),
        ("BL_elec", "dloss_BL_elec"),
        ("BL_mech", "dloss_BL_mech"),
        ("mean_stress", "dloss_mean_stress"),
        ("sxx", "dloss_sxx"),
        ("syy", "dloss_syy"),
        ("gamma", "dloss_gamma"),
    ]

    print(" | per-loss grads wrt raw params")
    for label, prefix in grad_groups:
        print(
            f" | {label:<11}: "
            f"dG={record.get(prefix + '_dG_rawvar', float('nan')):+.3e}  "
            f"dl={record.get(prefix + '_dl_rawvar', float('nan')):+.3e}  "
            f"da4={record.get(prefix + '_da4_rawvar', float('nan')):+.3e}"
        )


def _log_and_save(model, it, start_time, tf_dict_sample, record_save, is_last_iteration,
                  phase_name="unknown", step_mode=0, monitor_info=None):
    """
    Logger & saver for 4-stage 180DW training.
    Responsibilities:
      1) choose fetch_dict by step_mode
      2) sess.run(...)
      3) build one flat record
      4) append csv
      5) print summary
      6) optionally save 1D slice
    """
    now = datetime.datetime.now()
    elapsed = (now - start_time).total_seconds()
    K_LOG = 10

    if not hasattr(model, "_log_state"):
        model._log_state = {
            "prev_params": None,
            "loss_hist": {
                "loss_GL_raw": [],
                "loss_BL_elec_raw": [],
                "loss_BL_mech_raw": [],
            }
        }

    # Build fetches only once
    _build_fetches_once(model)

    # Select fetch dict
    if step_mode == 1:
        fetch_dict = model._fetches_step1
    elif step_mode == 2:
        fetch_dict = model._fetches_step2
    elif step_mode in [3, 4]:
        fetch_dict = model._fetches_step34
    elif step_mode == 5:
        fetch_dict = model._fetches_step5
    else:
        raise ValueError(f"Unknown step_mode: {step_mode}")

    fetch_dict = {k: v for k, v in fetch_dict.items() if v is not None}

    # Run TF
    out = model.sess.run(fetch_dict, feed_dict=tf_dict_sample)

    # Build one record row
    record = _build_record(
        model=model,
        out=out,
        it=it,
        elapsed=elapsed,
        phase_name=phase_name,
        step_mode=step_mode,
        k_log=K_LOG,
        monitor_info=monitor_info,
    )

    if monitor_info is None:
        record["dG"] = float("nan")
        record["dl"] = float("nan")
        record["da4"] = float("nan")
        record["rel_dG"] = float("nan")
        record["rel_dl"] = float("nan")
        record["rel_da4"] = float("nan")
    else:
        record["dG"] = float(monitor_info.get("dG", float("nan")))
        record["dl"] = float(monitor_info.get("dl", float("nan")))
        record["da4"] = float(monitor_info.get("da4", float("nan")))
        record["rel_dG"] = float(monitor_info.get("rel_dG", float("nan")))
        record["rel_dl"] = float(monitor_info.get("rel_dl", float("nan")))
        record["rel_da4"] = float(monitor_info.get("rel_da4", float("nan")))

    # Save csv
    csv_path = model._log_csv_path_merged
    fieldnames = _get_fieldnames(model, record, k_log=K_LOG)
    _append_record_csv(csv_path, record, fieldnames)

    # Print summary
    _print_summary(record, phase_name, step_mode)

    if (it % record_save == 0) or is_last_iteration:
        _print_per_loss_grads(record)

    # Save 1D slice
    save_full_results_cond = (it % record_save == 0)
    if save_full_results_cond or is_last_iteration:
        base_out = getattr(model, "results_dir", "History/results")
        os.makedirs(os.path.join(base_out, "1D_csv"), exist_ok=True)

        y0, z0 = 8, 8
        nx = 200
        y_tag = str(y0).replace(".", "p")
        z_tag = str(z0).replace(".", "p")
        out_csv_1d = os.path.join(base_out, "1D_csv", f"step_{it:06d}_y{y_tag}_z{z_tag}.csv")

        save_csv_1D(
            model=model,
            filename=out_csv_1d,
            input_min=model.input_min,
            input_max=model.input_max,
            y0=y0, z0=z0, nx=nx,
            step_mode=step_mode,
        )
        print(f"✅ Training log appended to: {csv_path}")
        print(f"✅ 1D slice saved to: {out_csv_1d}")


def save_csv_1D(model, filename, input_min, input_max, y0=8.5, z0=8.5, nx=200, step_mode=0):
    import os
    import csv
    import numpy as np

    y0_use = float(np.clip(y0, input_min[1], input_max[1]))
    z0_use = float(np.clip(z0, input_min[2], input_max[2]))

    x_line = np.linspace(input_min[0], input_max[0], int(nx), dtype=np.float64)
    y_line = np.full_like(x_line, y0_use, dtype=np.float64)
    z_line = np.full_like(x_line, z0_use, dtype=np.float64)
    r_line = np.stack([x_line, y_line, z_line], axis=1)

    if step_mode == 5:
        if not hasattr(model, "Pz_stage5_cache") or model.Pz_stage5_cache is None:
            raise ValueError("Stage5 save_csv_1D requested, but model.Pz_stage5_cache is None.")

        feed_pz_line = {
            model.x_eqn_tf: r_line[:, 0:1],
            model.y_eqn_tf: r_line[:, 1:2],
            model.z_eqn_tf: r_line[:, 2:3],
            model.alpha_warm_tf: 1.0,
        }
        fetched = model.predict_all_stage5(r_line)
    else:
        fetched = model.predict_all(r_line)

    # 完全统一索引
    Pz = np.array(fetched[2]).reshape(-1)
    H_elas = np.array(fetched[3]).reshape(-1)
    H_grad = np.array(fetched[4]).reshape(-1)
    H_sep = np.array(fetched[6]).reshape(-1)

    eps_ela = np.array(fetched[8])
    eps_sp = np.array(fetched[9])
    eps_tot = np.array(fetched[10])
    sigma = np.array(fetched[13])

    Eps_tot_xx = eps_tot[:, 0, 0]
    Eps_tot_yy = eps_tot[:, 1, 1]
    Eps_tot_zz = eps_tot[:, 2, 2]

    Eps_sp_xx = eps_sp[:, 0, 0]
    Eps_sp_yy = eps_sp[:, 1, 1]
    Eps_sp_zz = eps_sp[:, 2, 2]

    Eps_ela_xx = eps_ela[:, 0, 0]
    Eps_ela_yy = eps_ela[:, 1, 1]
    Eps_ela_zz = eps_ela[:, 2, 2]

    Sigma_xx = sigma[:, 0, 0]
    Sigma_yy = sigma[:, 1, 1]
    Sigma_zz = sigma[:, 2, 2]

    out_dir = os.path.dirname(filename)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "x", "y", "z", "Pz",
            "H_elas", "H_grad", "H_sep",
            "Eps_tot_xx", "Eps_tot_yy", "Eps_tot_zz",
            "Eps_sp_xx", "Eps_sp_yy", "Eps_sp_zz",
            "Eps_ela_xx", "Eps_ela_yy", "Eps_ela_zz",
            "Sigma_xx", "Sigma_yy", "Sigma_zz",
        ])

        for i in range(len(Pz)):
            writer.writerow([
                x_line[i], y_line[i], z_line[i], Pz[i],
                H_elas[i], H_grad[i], H_sep[i],
                Eps_tot_xx[i], Eps_tot_yy[i], Eps_tot_zz[i],
                Eps_sp_xx[i], Eps_sp_yy[i], Eps_sp_zz[i],
                Eps_ela_xx[i], Eps_ela_yy[i], Eps_ela_zz[i],
                Sigma_xx[i], Sigma_yy[i], Sigma_zz[i],
            ])