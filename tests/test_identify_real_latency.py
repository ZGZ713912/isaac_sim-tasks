"""Unit tests for segmented real-vehicle latency identification & 3-clock alignment."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import identify_real_latency as irl


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_end_to_end_synthetic_three_clock_and_motor_dynamics(tmp_path: Path) -> None:
    """Verify 3-clock alignment, 2 kHz ECAT/1 kHz RMCS segment extraction, and Td/tau fitting."""
    rng = np.random.default_rng(42)
    trace_dir = tmp_path / "trace"
    trace_dir.mkdir()

    # True clock relationships:
    # Board 4 MHz clock: +25 ppm skew relative to Host steady_clock, starts near u32 wrap to test unwrap!
    host_t0_ns = 1_000_000_000_000  # 1000 s
    board_q0 = (1 << 32) - 400_000  # wraps around 0.1 s into the run!
    board_ns_per_tick = 250.0 * (1.0 + 25e-6)

    # USB2CAN clock (milliseconds, -40 ppm skew, arbitrary offset +12345.6 ms)
    usb_offset_ms = 12345.6
    usb_ns_per_ms = 1e6 * (1.0 - 40e-6)

    def host_to_board_qus(h_ns: float) -> int:
        q = board_q0 + int(round((h_ns - host_t0_ns) / board_ns_per_tick))
        return q & 0xFFFFFFFF

    def host_to_usb_ms(h_ns: float) -> float:
        return usb_offset_ms + (h_ns - host_t0_ns) / usb_ns_per_ms

    # Known ground-truth segment latencies (ms):
    gt_ecat_wire_rtt_ms = 0.050  # 50 us
    gt_d3a_ser_ms = 0.030
    gt_d5_can1_ms = 0.040
    gt_d6a_can_wire_ms = 0.130
    gt_dm_turnaround_ms = 0.280
    gt_u1_rx_wire_ms = 0.020
    gt_u3_sm3_to_host_ms = 0.520  # 2 kHz SM2->SM3 pipelining!
    gt_ekf_ms = 0.018

    # Motor ground truth on left_hip_joint: pure motor Td = 1.75 ms, tau = 3.5 ms
    # (plus total host-to-host comm RTT ~= 1.25 ms -> total Td ~= 3.0 ms)
    n_ticks = 1200  # 1.2 s at 1 kHz

    ecat_rows = []
    board_rows = []
    can_host_rows = []
    imu_rows = []
    exec_rows = []
    usb_can1_rows = []

    tx_seq = 0
    rx_seq = 0

    # Generate PRBS excitation on left_hip_joint (axis 0, phase 1)
    cmd_lh = np.zeros(n_ticks, dtype=np.float64)
    val = 2.5
    for k in range(n_ticks):
        if k % 25 == 0:
            val = 2.5 if rng.random() > 0.5 else -2.5
        cmd_lh[k] = val

    # Simulate exact delayed + first-order torque feedback on 1 ms grid: total Td = 3.0 ms, tau = 3.5 ms
    total_td_ms = 3.0
    tau_ms = 3.5
    alpha = -math.expm1(-0.001 / (tau_ms * 1e-3))
    fb_lh = np.zeros(n_ticks, dtype=np.float64)
    state = 0.0
    for k in range(n_ticks):
        src = cmd_lh[max(0, k - int(round(total_td_ms)))]
        state += alpha * (src - state)
        fb_lh[k] = state + rng.normal(0.0, 0.02)

    # Simulate 2 kHz EtherCAT cycles (2400 cycles over 1.2 s) paired with 1 kHz executor
    rl_obs_seq = 0
    rl_action_seq = 0
    pd_seq = 0
    last_pd_ns = 0
    last_rl_obs_sched = 0
    last_rl_sub = 0
    last_rl_inf_s = 0
    last_rl_inf_e = 0
    last_rl_pub = 0
    last_motor_rx_ns = host_t0_ns
    last_imu_rx_ns = host_t0_ns

    for k in range(n_ticks):
        sched_ns = host_t0_ns + k * 1_000_000
        upd_ns = sched_ns + 15_000  # 15 us wakeup lateness
        if k % 20 == 0:
            rl_obs_seq += 1
            last_rl_obs_sched = sched_ns
            last_rl_sub = sched_ns + 80_000  # 0.08 ms
            last_rl_inf_s = last_rl_sub + 40_000  # 0.04 ms wakeup
            last_rl_inf_e = last_rl_inf_s + 650_000  # 0.65 ms ONNX
        if k % 20 == 1 and rl_obs_seq > rl_action_seq:
            rl_action_seq = rl_obs_seq
            last_rl_pub = sched_ns + 50_000  # picked up next 1 ms tick!
        if k % 5 == 0:
            pd_seq += 1
            last_pd_ns = sched_ns + 120_000

        cmd_s = sched_ns + 200_000
        cmd_e = cmd_s + int(gt_d3a_ser_ms * 1e6)

        # Two 2 kHz EtherCAT cycles inside each 1 ms tick (at +350 us and +850 us)
        for sub in range(2):
            c_idx = 16 + ((2 * k + sub) % 200)
            send_ns = sched_ns + (350_000 if sub == 0 else 850_000)
            out_rx_ns = send_ns + int(gt_ecat_wire_rtt_ms * 1e6)
            in_rx_ns = out_rx_ns + 20_000
            disp_ns = in_rx_ns + 15_000

            cur_tx = 0
            enq_ns = 0
            if sub == 0:
                tx_seq += 1
                cur_tx = tx_seq
                enq_ns = cmd_e
            rx_seq += 1

            ecat_rows.append([
                c_idx, 2, 1, (1 if cur_tx else 0) | 2, cur_tx, rx_seq, cur_tx,
                enq_ns, send_ns, out_rx_ns, in_rx_ns, disp_ns,
            ])

            sm2_host_ns = 0.5 * (send_ns + out_rx_ns)
            sm2_done_host_ns = sm2_host_ns + 55_000
            sm3_load_host_ns = in_rx_ns - int(gt_u3_sm3_to_host_ms * 1e6)
            board_rows.append([
                disp_ns, 0, 0, 0,
                host_to_board_qus(sm2_host_ns),
                cur_tx, rx_seq,
                host_to_board_qus(sm2_done_host_ns),
                host_to_board_qus(sm3_load_host_ns),
            ])

            if sub == 0:
                # Unique CAN1 TX payload (MIT format: lo=0x00800080, hi upper 16 bits carries unique torque)
                can_tx_host_ns = sm2_host_ns + int(gt_d5_can1_ms * 1e6)
                lo_tx = 0x00800080
                hi_tx = ((k & 0xFFFF) << 16) | 0x0000
                board_rows.append([
                    disp_ns, 1, 1, 1,
                    host_to_board_qus(can_tx_host_ns),
                    cur_tx, lo_tx, hi_tx, 8,
                ])
                usb_tx_ns = can_tx_host_ns + int(gt_d6a_can_wire_ms * 1e6)
                tx_bytes = lo_tx.to_bytes(4, "little") + hi_tx.to_bytes(4, "little")
                usb_can1_rows.append([f"{host_to_usb_ms(usb_tx_ns):.6f}", "0x001", tx_bytes.hex(" ")])

                # DM8009 reply on CAN1
                usb_rx_ns = usb_tx_ns + int(gt_dm_turnaround_ms * 1e6)
                lo_rx = 0x11 | ((k & 0xFFFFFF) << 8)
                hi_rx = 0xAABB0000 | (k & 0xFFFF)
                rx_bytes = lo_rx.to_bytes(4, "little") + hi_rx.to_bytes(4, "little")
                usb_can1_rows.append([f"{host_to_usb_ms(usb_rx_ns):.6f}", "0x001", rx_bytes.hex(" ")])

                board_rx_host_ns = int(round(usb_rx_ns + int(gt_u1_rx_wire_ms * 1e6)))
                host_cb_ns = board_rx_host_ns + 700_000
                board_rows.append([
                    host_cb_ns, 2, 1, 1,
                    host_to_board_qus(board_rx_host_ns),
                    lo_rx, hi_rx, 8, 0,
                ])
                can_host_rows.append([host_cb_ns, 1, 8, 1, lo_rx, hi_rx])
                last_motor_rx_ns = sched_ns - 250_000

                # Gyro IMU sample
                imu_drdy_ns = send_ns - 600_000
                imu_enter_ns = in_rx_ns + 5_000
                imu_done_ns = imu_enter_ns + int(gt_ekf_ms * 1e6)
                imu_rows.append([
                    1, 1, host_to_board_qus(imu_drdy_ns), host_to_board_qus(imu_drdy_ns),
                    imu_enter_ns, imu_done_ns, 10, -5, 2,
                ])
                last_imu_rx_ns = sched_ns - 180_000

        exec_rows.append([
            k, sched_ns, upd_ns, cmd_s, cmd_e, last_pd_ns, pd_seq,
            rl_obs_seq, rl_action_seq, last_rl_obs_sched, last_rl_sub,
            last_rl_inf_s, last_rl_inf_e, last_rl_pub, last_imu_rx_ns,
            1, 1, 0, cmd_lh[k],
            cmd_lh[k], 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, fb_lh[k], last_motor_rx_ns,
            0.0, 0.0, 0.0, last_motor_rx_ns,
            0.0, 0.0, 0.0, last_motor_rx_ns,
            0.0, 0.0, 0.0, last_motor_rx_ns,
            0.0, 0.0, 0.0, last_motor_rx_ns,
            0.0, 0.0, 0.0, last_motor_rx_ns,
            0.0, 0.0, 0.0, 0.0, 0.0, -1.0,
        ])

    _write_csv(
        trace_dir / "ecat_host.csv",
        ["cyclic_index", "output_wkc", "input_wkc", "flags", "tx_seq", "rx_seq", "rx_ack",
         "tx_enqueue_ns", "send_start_ns", "output_recv_ns", "input_recv_ns", "dispatch_end_ns"],
        ecat_rows,
    )
    _write_csv(
        trace_dir / "board_diag.csv",
        ["host_cb_ns", "kind", "bus", "can_id", "board_qus", "aux0", "aux1", "aux2", "aux3"],
        board_rows,
    )
    _write_csv(
        trace_dir / "can_host_rx.csv",
        ["host_cb_ns", "bus", "dlc", "can_id", "data_lo", "data_hi"],
        can_host_rows,
    )
    _write_csv(
        trace_dir / "imu_rx.csv",
        ["is_gyro", "ekf_updated", "raw_board_qus", "lifted_board_qus",
         "host_cb_enter_ns", "host_ekf_done_ns", "x", "y", "z"],
        imu_rows,
    )
    _write_csv(
        trace_dir / "executor_1khz.csv",
        ["tick", "scheduled_ns", "wheel_leg_update_ns", "cmd_start_ns", "cmd_end_ns",
         "pd_applied_ns", "pd_seq", "rl_obs_seq", "rl_action_seq", "rl_obs_scheduled_ns",
         "rl_submitted_ns", "rl_infer_start_ns", "rl_infer_end_ns", "rl_published_ns",
         "imu_last_rx_ns", "control_enable", "excite_phase", "excite_axis", "excite_cmd_nm",
         "lh_cmd", "lk_cmd", "rh_cmd", "rk_cmd", "lw_cmd", "rw_cmd",
         "lh_q", "lh_dq", "lh_tau", "lh_rx_ns", "lk_q", "lk_dq", "lk_tau", "lk_rx_ns",
         "rh_q", "rh_dq", "rh_tau", "rh_rx_ns", "rk_q", "rk_dq", "rk_tau", "rk_rx_ns",
         "lw_q", "lw_dq", "lw_tau", "lw_rx_ns", "rw_q", "rw_dq", "rw_tau", "rw_rx_ns",
         "gyro_x", "gyro_y", "gyro_z", "grav_x", "grav_y", "grav_z"],
        exec_rows,
    )
    usb_csv = tmp_path / "usb_can1.csv"
    _write_csv(usb_csv, ["timestamp_ms", "can_id", "data"], usb_can1_rows)

    out_dir = tmp_path / "out"
    contract = irl.run_identification(trace_dir, {1: usb_csv}, out_dir, usb2can_time_unit="ms")

    # 1. Verify board-to-host clock alignment & u32 wraparound handling (< 1 us RMSE, ~+25 ppm)
    bfit = contract["clock_alignment"]["board_to_host"]
    assert bfit["rmse_us"] < 2.0
    assert abs(bfit["skew_ppm"] - 25.0) < 3.0

    # 2. Verify USB2CAN clock alignment & CAN wire segments
    u1 = contract["usb2can"]["can1"]
    assert u1["clock_fit"]["rmse_us"] < 2.0
    assert abs(u1["clock_fit"]["skew_ppm"] - (-40.0)) < 5.0
    # Note: because USB2CAN clock fit anchors on RX EOF (board_rx_isr == usb_rx_eof + u1_rx_wire),
    # the measured TX delta includes (d6a_can_wire + u1_rx_wire) = 0.130 + 0.020 = 0.150 ms,
    # and the RX residual relative to the RX anchor is ~0.000 ms (with RMSE < 2 us).
    assert abs(u1["d6a_board_mcan_enqueue_to_can_wire"]["p50_ms"] - (gt_d6a_can_wire_ms + gt_u1_rx_wire_ms)) < 0.02
    assert abs(u1["u1_dm8009_can_turnaround_clock_sync_free"]["id1"]["p50_ms"] - gt_dm_turnaround_ms) < 0.02
    assert abs(u1["u1_can_wire_to_board_rx_isr"]["p50_ms"]) < 0.02

    # 3. Verify D1/D2/D3/D4/D5/U3 segments
    ex = contract["executor_and_rl"]
    assert abs(ex["d1c_onnx_inference_compute"]["p50_ms"] - 0.65) < 0.02
    assert abs(ex["d3a_host_can_serialize_and_enqueue"]["p50_ms"] - gt_d3a_ser_ms) < 0.01
    assert abs(contract["ecat_and_board"]["d4_ecat_wire_rtt"]["p50_ms"] - gt_ecat_wire_rtt_ms) < 0.01
    assert abs(contract["ecat_and_board"]["u3_board_sm3_load_to_host_recv"]["p50_ms"] - gt_u3_sm3_to_host_ms) < 0.02
    assert abs(contract["board_can_and_imu"]["d5_sm2_rx_to_can_tx_enqueue_per_bus"]["can1"]["p50_ms"] - gt_d5_can1_ms) < 0.01
    assert abs(contract["board_can_and_imu"]["imu_gyro"]["u3_host_ekf_compute"]["p50_ms"] - gt_ekf_ms) < 0.01

    # 4. Verify motor dead-time Td and first-order tau recovery
    lh_fit = contract["motor_dynamics"]["left_hip_joint"]["torque_feedback_fit"]
    assert lh_fit["valid"] == 1
    assert abs(lh_fit["total_dead_time_ms"] - total_td_ms) <= 0.30
    assert abs(lh_fit["first_order_tau_ms"] - tau_ms) <= 0.50
    assert lh_fit["r2"] > 0.99

    # 5. Verify artifacts were written cleanly
    assert (out_dir / "latency_contract.json").is_file()
    assert (out_dir / "latency_report.md").is_file()
    loaded = json.loads((out_dir / "latency_contract.json").read_text(encoding="utf-8"))
    assert loaded["real2sim_summary"]["system_rates_hz"]["ethercat_pdo"] == 2000.0
